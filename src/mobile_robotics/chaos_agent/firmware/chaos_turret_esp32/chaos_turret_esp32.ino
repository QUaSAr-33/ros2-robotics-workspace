/*
 * chaos_turret_esp32.ino
 * Reactive 2-Axis Pan/Tilt Servo Turret + Dual-Flywheel Pusher Projectile Launcher
 * Compatible with ESP32 DevKit (ESP32Servo) and Arduino AVR/Mega (Servo.h).
 *
 * Host Serial Protocol @ 115200 baud (newline-terminated):
 *   P<pan_deg> T<tilt_deg> F<0|1> S<0|1> B<behavior_id>\n
 *   - pan_deg  : 0..180 deg (pan servo)
 *   - tilt_deg : 0..180 deg (tilt servo)
 *   - F        : flywheel MOSFET/ESC enable (0=off, 1=spin)
 *   - S        : pusher servo shot trigger (1 triggers feed stroke)
 *   - B        : behavior code (0=IDLE, 1=YELLOW_FOLLOW, 2=PERSON_CHAOS, 3=RED_ATTACK)
 */

#if defined(ESP32)
  #include <ESP32Servo.h>
  static const int PIN_PAN = 18;
  static const int PIN_TILT = 19;
  static const int PIN_PUSHER = 21;
  static const int PIN_FLYWHEEL = 22;
  static const int PIN_LED = 2;
#else
  #include <Servo.h>
  static const int PIN_PAN = 9;
  static const int PIN_TILT = 10;
  static const int PIN_PUSHER = 6;
  static const int PIN_FLYWHEEL = 5;
  static const int PIN_LED = LED_BUILTIN;
#endif

static const int PUSHER_REST_DEG = 30;
static const int PUSHER_FIRE_DEG = 105;
static const unsigned long FIRE_STROKE_MS = 180;
static const unsigned long FIRE_RECOVER_MS = 220;

Servo panServo;
Servo tiltServo;
Servo pusherServo;

int panDeg = 90;
int tiltDeg = 90;
bool flywheelOn = false;
int behaviorCode = 0;
unsigned long shotsFired = 0;

bool firingActive = false;
unsigned long fireStartMs = 0;
String rxLine;

void applyCommand(const String &line) {
  int nextPan = panDeg;
  int nextTilt = tiltDeg;
  int nextFly = flywheelOn ? 1 : 0;
  int triggerShot = 0;
  int nextBehavior = behaviorCode;

  int pIdx = line.indexOf('P');
  int tIdx = line.indexOf('T');
  int fIdx = line.indexOf('F');
  int sIdx = line.indexOf('S');
  int bIdx = line.indexOf('B');

  if (pIdx >= 0) nextPan = line.substring(pIdx + 1).toInt();
  if (tIdx >= 0) nextTilt = line.substring(tIdx + 1).toInt();
  if (fIdx >= 0) nextFly = line.substring(fIdx + 1).toInt();
  if (sIdx >= 0) triggerShot = line.substring(sIdx + 1).toInt();
  if (bIdx >= 0) nextBehavior = line.substring(bIdx + 1).toInt();

  panDeg = constrain(nextPan, 10, 170);
  tiltDeg = constrain(nextTilt, 20, 150);
  flywheelOn = (nextFly > 0);
  behaviorCode = constrain(nextBehavior, 0, 3);

  panServo.write(panDeg);
  tiltServo.write(tiltDeg);
  digitalWrite(PIN_FLYWHEEL, flywheelOn ? HIGH : LOW);

  if (triggerShot > 0 && flywheelOn && !firingActive) {
    firingActive = true;
    fireStartMs = millis();
    pusherServo.write(PUSHER_FIRE_DEG);
    shotsFired++;
  }

  Serial.print("ACK P:");
  Serial.print(panDeg);
  Serial.print(" T:");
  Serial.print(tiltDeg);
  Serial.print(" F:");
  Serial.print(flywheelOn ? 1 : 0);
  Serial.print(" B:");
  Serial.print(behaviorCode);
  Serial.print(" SHOTS:");
  Serial.println(shotsFired);
}

void updateMechanisms() {
  unsigned long now = millis();
  if (firingActive) {
    unsigned long elapsed = now - fireStartMs;
    if (elapsed >= FIRE_STROKE_MS + FIRE_RECOVER_MS) {
      firingActive = false;
    } else if (elapsed >= FIRE_STROKE_MS) {
      pusherServo.write(PUSHER_REST_DEG);
    }
  }

  // Visual behavior LED cadence: chaos mode strobes rapidly; attack stays solid
  if (behaviorCode == 3) {
    digitalWrite(PIN_LED, HIGH);
  } else if (behaviorCode == 2) {
    digitalWrite(PIN_LED, ((now / 65) % 2) == 0 ? HIGH : LOW);
  } else if (behaviorCode == 1) {
    digitalWrite(PIN_LED, ((now / 350) % 2) == 0 ? HIGH : LOW);
  } else {
    digitalWrite(PIN_LED, LOW);
  }
}

void setup() {
  Serial.begin(115200);
  pinMode(PIN_FLYWHEEL, OUTPUT);
  pinMode(PIN_LED, OUTPUT);
  digitalWrite(PIN_FLYWHEEL, LOW);

  panServo.attach(PIN_PAN);
  tiltServo.attach(PIN_TILT);
  pusherServo.attach(PIN_PUSHER);

  panServo.write(panDeg);
  tiltServo.write(tiltDeg);
  pusherServo.write(PUSHER_REST_DEG);
}

void loop() {
  while (Serial.available() > 0) {
    char c = (char)Serial.read();
    if (c == '\n' || c == '\r') {
      rxLine.trim();
      if (rxLine.length() > 0) {
        applyCommand(rxLine);
      }
      rxLine = "";
    } else if (rxLine.length() < 96) {
      rxLine += c;
    }
  }
  updateMechanisms();
}
