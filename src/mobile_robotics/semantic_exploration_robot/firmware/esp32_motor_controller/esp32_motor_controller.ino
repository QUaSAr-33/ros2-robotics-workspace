/*
 * esp32_motor_controller.ino
 * ==========================
 * Firmware for ESP32 / Arduino — differential drive motor controller.
 *
 * Receives commands from motor_control_node.py over USB serial:
 *   "L<float> R<float>\n"   e.g.  "L120.5 R-80.3\n"
 *   "STOP\n"                emergency stop
 *   "PING\n"                heartbeat check
 *
 * Sends encoder feedback every ENCODER_REPORT_MS ms:
 *   "E<long> <long>\n"      left_ticks right_ticks (cumulative)
 *
 * Sends status every STATUS_REPORT_MS ms:
 *   "S<float> <float> <float> <float>\n"
 *   left_rpm actual, right_rpm actual, battery_mv, temperature_c
 *
 * Hardware wiring:
 *   Motor driver: L298N or TB6612FNG
 *   Left motor:   IN1=GPIO25, IN2=GPIO26, ENA/PWM=GPIO27
 *   Right motor:  IN3=GPIO14, IN4=GPIO12, ENB/PWM=GPIO13
 *   Left encoder: A=GPIO34, B=GPIO35   (interrupt pins)
 *   Right encoder: A=GPIO36, B=GPIO39
 *   Battery sense: GPIO32 (voltage divider: R1=10k, R2=3.3k → 0-3.3V range)
 *
 * Dependencies:
 *   - Arduino-ESP32 core
 *   - No external libraries required
 *
 * Flash settings:
 *   Board: ESP32 Dev Module
 *   CPU Freq: 240 MHz
 *   Baud: 115200
 */

#include <Arduino.h>

// ── Pin definitions ──────────────────────────────────────────────────────────
#define MOTOR_L_IN1   25
#define MOTOR_L_IN2   26
#define MOTOR_L_PWM   27
#define MOTOR_R_IN3   14
#define MOTOR_R_IN4   12
#define MOTOR_R_PWM   13

#define ENC_L_A       34
#define ENC_L_B       35
#define ENC_R_A       36
#define ENC_R_B       39

#define BATTERY_PIN   32

// ── Constants ────────────────────────────────────────────────────────────────
#define PWM_FREQ        20000    // Hz  (above hearing range)
#define PWM_RESOLUTION  8        // bits → 0..255
#define PWM_CHANNEL_L   0
#define PWM_CHANNEL_R   1

#define TICKS_PER_REV   360      // encoder ticks per wheel revolution
#define GEAR_RATIO      1.0      // set if motor has gearbox
#define RPM_SAMPLE_MS   100      // compute RPM every 100 ms
#define ENCODER_REPORT_MS 50     // send encoder data at 20 Hz
#define STATUS_REPORT_MS  500    // send status at 2 Hz
#define WATCHDOG_MS       600    // stop motors if no command for 600 ms

#define MAX_RPM         220.0f
#define BATT_R1         10000.0f  // voltage divider R1 (ohms)
#define BATT_R2         3300.0f   // voltage divider R2 (ohms)
#define ADC_REF_MV      3300.0f

// ── Encoder state (volatile — modified in ISR) ───────────────────────────────
volatile long enc_l_ticks = 0;
volatile long enc_r_ticks = 0;

void IRAM_ATTR enc_l_isr() {
  enc_l_ticks += (digitalRead(ENC_L_B) == HIGH) ? 1 : -1;
}
void IRAM_ATTR enc_r_isr() {
  enc_r_ticks += (digitalRead(ENC_R_B) == HIGH) ? 1 : -1;
}

// ── Control state ────────────────────────────────────────────────────────────
float target_rpm_l = 0.0f;
float target_rpm_r = 0.0f;
float actual_rpm_l = 0.0f;
float actual_rpm_r = 0.0f;

long  last_enc_l   = 0;
long  last_enc_r   = 0;
unsigned long last_rpm_time     = 0;
unsigned long last_enc_report   = 0;
unsigned long last_status_report= 0;
unsigned long last_cmd_time     = 0;

bool  estop = false;

// ── Simple PI controller per wheel ───────────────────────────────────────────
struct PIController {
  float kp, ki;
  float integral;
  float max_output;

  float update(float error, float dt_s) {
    integral += error * dt_s;
    integral  = constrain(integral, -max_output / ki, max_output / ki);
    return constrain(kp * error + ki * integral, -max_output, max_output);
  }
};

PIController pi_l = {1.2f, 0.4f, 0.0f, 255.0f};
PIController pi_r = {1.2f, 0.4f, 0.0f, 255.0f};

// ── Utilities ────────────────────────────────────────────────────────────────
void set_motor(int in1, int in2, int pwm_ch, float rpm) {
  rpm = constrain(rpm, -MAX_RPM, MAX_RPM);
  int pwm = (int)(abs(rpm) / MAX_RPM * 255);
  if (rpm > 0) {
    digitalWrite(in1, HIGH); digitalWrite(in2, LOW);
  } else if (rpm < 0) {
    digitalWrite(in1, LOW);  digitalWrite(in2, HIGH);
  } else {
    digitalWrite(in1, LOW);  digitalWrite(in2, LOW);
  }
  ledcWrite(pwm_ch, pwm);
}

void stop_all() {
  set_motor(MOTOR_L_IN1, MOTOR_L_IN2, PWM_CHANNEL_L, 0);
  set_motor(MOTOR_R_IN3, MOTOR_R_IN4, PWM_CHANNEL_R, 0);
  target_rpm_l = 0; target_rpm_r = 0;
  pi_l.integral = 0; pi_r.integral = 0;
}

float read_battery_mv() {
  int raw = analogRead(BATTERY_PIN);
  float v_adc = (float)raw / 4095.0f * ADC_REF_MV;
  return v_adc * (BATT_R1 + BATT_R2) / BATT_R2;
}

// ── Serial command parser ────────────────────────────────────────────────────
String serial_buf = "";

void parse_command(const String& cmd) {
  if (cmd.startsWith("L")) {
    int space = cmd.indexOf(' ');
    if (space > 0) {
      target_rpm_l = cmd.substring(1, space).toFloat();
      target_rpm_r = cmd.substring(space + 2).toFloat();  // skip 'R'
      last_cmd_time = millis();
      estop = false;
    }
  } else if (cmd == "STOP") {
    estop = true;
    stop_all();
  } else if (cmd == "PING") {
    Serial.println("PONG");
  } else if (cmd == "RESET_ENC") {
    noInterrupts();
    enc_l_ticks = enc_r_ticks = 0;
    last_enc_l  = last_enc_r  = 0;
    interrupts();
    Serial.println("ENC_RESET");
  }
}

// ── Setup ────────────────────────────────────────────────────────────────────
void setup() {
  Serial.begin(115200);
  Serial.println("ESP32_MOTOR_CTRL_V1.0");

  // Motor pins
  pinMode(MOTOR_L_IN1, OUTPUT); pinMode(MOTOR_L_IN2, OUTPUT);
  pinMode(MOTOR_R_IN3, OUTPUT); pinMode(MOTOR_R_IN4, OUTPUT);

  // PWM channels
  ledcSetup(PWM_CHANNEL_L, PWM_FREQ, PWM_RESOLUTION);
  ledcSetup(PWM_CHANNEL_R, PWM_FREQ, PWM_RESOLUTION);
  ledcAttachPin(MOTOR_L_PWM, PWM_CHANNEL_L);
  ledcAttachPin(MOTOR_R_PWM, PWM_CHANNEL_R);

  // Encoder pins
  pinMode(ENC_L_A, INPUT_PULLUP); pinMode(ENC_L_B, INPUT_PULLUP);
  pinMode(ENC_R_A, INPUT_PULLUP); pinMode(ENC_R_B, INPUT_PULLUP);
  attachInterrupt(digitalPinToInterrupt(ENC_L_A), enc_l_isr, RISING);
  attachInterrupt(digitalPinToInterrupt(ENC_R_A), enc_r_isr, RISING);

  // ADC
  analogReadResolution(12);

  stop_all();
  last_cmd_time = millis();
}

// ── Main loop ────────────────────────────────────────────────────────────────
void loop() {
  unsigned long now = millis();

  // ── Read serial ────────────────────────────────────────────────────
  while (Serial.available()) {
    char c = Serial.read();
    if (c == '\n') {
      serial_buf.trim();
      if (serial_buf.length() > 0) parse_command(serial_buf);
      serial_buf = "";
    } else {
      serial_buf += c;
    }
  }

  // ── Watchdog ───────────────────────────────────────────────────────
  if ((now - last_cmd_time) > WATCHDOG_MS && !estop) {
    stop_all();
    estop = true;
  }

  // ── RPM calculation ────────────────────────────────────────────────
  if ((now - last_rpm_time) >= RPM_SAMPLE_MS) {
    float dt_s = (float)(now - last_rpm_time) / 1000.0f;
    noInterrupts();
    long el = enc_l_ticks; long er = enc_r_ticks;
    interrupts();

    float dl = (float)(el - last_enc_l);
    float dr = (float)(er - last_enc_r);
    actual_rpm_l = (dl / (float)TICKS_PER_REV) / dt_s * 60.0f / GEAR_RATIO;
    actual_rpm_r = (dr / (float)TICKS_PER_REV) / dt_s * 60.0f / GEAR_RATIO;

    last_enc_l   = el;
    last_enc_r   = er;
    last_rpm_time = now;

    // ── PI control ──────────────────────────────────────────────────
    if (!estop) {
      float err_l = target_rpm_l - actual_rpm_l;
      float err_r = target_rpm_r - actual_rpm_r;
      float out_l = target_rpm_l + pi_l.update(err_l, dt_s);
      float out_r = target_rpm_r + pi_r.update(err_r, dt_s);
      set_motor(MOTOR_L_IN1, MOTOR_L_IN2, PWM_CHANNEL_L, out_l);
      set_motor(MOTOR_R_IN3, MOTOR_R_IN4, PWM_CHANNEL_R, out_r);
    }
  }

  // ── Encoder report ─────────────────────────────────────────────────
  if ((now - last_enc_report) >= ENCODER_REPORT_MS) {
    noInterrupts();
    long el = enc_l_ticks; long er = enc_r_ticks;
    interrupts();
    Serial.print("E"); Serial.print(el);
    Serial.print(" ");  Serial.println(er);
    last_enc_report = now;
  }

  // ── Status report ──────────────────────────────────────────────────
  if ((now - last_status_report) >= STATUS_REPORT_MS) {
    float batt_mv = read_battery_mv();
    float temp_c  = temperatureRead();   // ESP32 internal sensor
    Serial.print("S");
    Serial.print(actual_rpm_l, 1); Serial.print(" ");
    Serial.print(actual_rpm_r, 1); Serial.print(" ");
    Serial.print(batt_mv, 0);      Serial.print(" ");
    Serial.println(temp_c, 1);
    last_status_report = now;
  }
}
