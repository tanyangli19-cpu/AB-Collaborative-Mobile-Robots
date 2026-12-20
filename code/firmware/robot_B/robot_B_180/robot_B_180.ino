
#include <WiFiS3.h>
#include <Servo.h>
#include <string.h>

// ==========================================
// ROBOT B - UNO R4 WiFi
// Differential Drive + Crane + Electromagnet
// Motion V2: bounded local wheel pulses
// ==========================================

// ---------- WiFi ----------
const char* ssid = "YOUR_WIFI_SSID";
const char* password = "YOUR_WIFI_PASSWORD";

WiFiServer server(80);

// ---------- TB6612FNG ----------
const int PWMA = 5;
const int AIN1 = 7;
const int AIN2 = 8;

const int PWMB = 6;
const int BIN1 = 9;
const int BIN2 = 10;

const int STBY = 4;

// Same direction convention as Robot A
const int LEFT_DIR = -1;
const int RIGHT_DIR = 1;

// ---------- Electromagnet ----------
const int MAGNET_PIN = 3;

// Assumes MOSFET trigger is active HIGH
const bool MAGNET_ACTIVE_HIGH = true;
bool magnetOn = false;

// ---------- 180-degree positional lifting servo ----------
const int SERVO_PIN = 11;
Servo crane;

const int SERVO_HOME_ANGLE = 90;     // Safe startup command (not measured position)
const int SERVO_PICKUP_ANGLE = 137; // Magnet down
const int SERVO_LIFT_ANGLE = 65;    // Magnet up
const unsigned long SERVO_STEP_MS = 40; // 1 degree per 40 ms

int liftAngle = SERVO_HOME_ANGLE;   // Last commanded angle, NOT sensor feedback
int liftTarget = SERVO_HOME_ANGLE;
unsigned long lastLiftStep = 0;

bool liftRunning = false;

// ---------- Safety ----------
const unsigned long DRIVE_TIMEOUT_MS = 600;
const int MIN_PULSE_MS = 20;
const int MAX_PULSE_MS = 150;

unsigned long lastDriveCommand = 0;
bool driveActive = false;

int currentLeft = 0;
int currentRight = 0;

// ==========================================
// MOTOR CONTROL
// ==========================================

void motorWrite(int pwm, int in1, int in2, int speed) {
  speed = constrain(speed, -255, 255);

  if (speed > 0) {
    digitalWrite(in1, HIGH);
    digitalWrite(in2, LOW);
    analogWrite(pwm, speed);
  } else if (speed < 0) {
    digitalWrite(in1, LOW);
    digitalWrite(in2, HIGH);
    analogWrite(pwm, -speed);
  } else {
    analogWrite(pwm, 0);
    digitalWrite(in1, LOW);
    digitalWrite(in2, LOW);
  }
}

void drive(int left, int right) {
  left = constrain(left, -255, 255);
  right = constrain(right, -255, 255);

  motorWrite(PWMA, AIN1, AIN2, left * LEFT_DIR);
  motorWrite(PWMB, BIN1, BIN2, right * RIGHT_DIR);

  currentLeft = left;
  currentRight = right;

  lastDriveCommand = millis();
  driveActive = (left != 0 || right != 0);
}

void stopDrive() {
  drive(0, 0);
}

// ==========================================
// CRANE CONTROL
// ==========================================

void stopLift() {
  // Hold the most recently commanded angle; do not detach the servo.
  liftTarget = liftAngle;
  liftRunning = false;
}

bool setLiftTarget(int angle) {
  if (angle < SERVO_LIFT_ANGLE || angle > SERVO_PICKUP_ANGLE) {
    return false;
  }
  liftTarget = angle;
  liftRunning = (liftTarget != liftAngle);
  return true;
}

void updateLift() {
  if (!liftRunning) return;

  unsigned long now = millis();
  if (now - lastLiftStep < SERVO_STEP_MS) return;
  lastLiftStep = now;

  if (liftAngle < liftTarget) liftAngle++;
  else if (liftAngle > liftTarget) liftAngle--;

  crane.write(liftAngle);
  if (liftAngle == liftTarget) {
    liftRunning = false;
    Serial.print("LIFT REACHED COMMANDED ANGLE: ");
    Serial.println(liftAngle);
  }
}

// ==========================================
// MAGNET CONTROL
// ==========================================

void setMagnet(bool on) {
  magnetOn = on;

  bool outputHigh = MAGNET_ACTIVE_HIGH ? on : !on;
  digitalWrite(MAGNET_PIN, outputHigh ? HIGH : LOW);
}

// ==========================================
// SAFETY WATCHDOG
// ==========================================

void updateSafety() {
  // Stop wheels when drive commands stop arriving
  if (driveActive &&
      millis() - lastDriveCommand > DRIVE_TIMEOUT_MS) {
    stopDrive();
    Serial.println("WATCHDOG: DRIVE STOP");
  }

  // Non-blocking positional-servo stepping.
  // Freeze movement if Wi-Fi disconnects; magnet state is preserved.
  if (WiFi.status() == WL_CONNECTED) {
    updateLift();
  }

  // If WiFi is lost, stop mechanical motion.
  // Magnet state is preserved to avoid
  // automatically dropping a suspended load.
  if (WiFi.status() != WL_CONNECTED) {
    if (driveActive) stopDrive();
    if (liftRunning) stopLift();
  }
}

// ==========================================
// HTTP HELPERS
// ==========================================

int getIntParam(String path, String key, int fallback) {
  String token = key + "=";
  int start = path.indexOf(token);

  if (start < 0) return fallback;

  start += token.length();

  int end = path.indexOf('&', start);
  if (end < 0) end = path.length();

  return path.substring(start, end).toInt();
}

void sendResponse(WiFiClient &client, String body) {
  client.println("HTTP/1.1 200 OK");
  client.println("Content-Type: text/plain");
  client.println("Connection: close");
  client.println();
  client.println(body);
}

// Strict decimal parser: no partial numbers, overflow or extra parameters.
bool parsePulseInt(const String &value, int &out) {
  if (value.length() == 0 || value.length() > 4) return false;
  unsigned int i = 0;
  bool negative = value[0] == '-';
  if (negative) i++;
  if (i == value.length()) return false;
  int n = 0;
  for (; i < value.length(); i++) {
    char c = value[i];
    if (c < '0' || c > '9') return false;
    n = n * 10 + (c - '0');
  }
  out = negative ? -n : n;
  return true;
}

void sendPulseResponse(WiFiClient &client, int code, const char *body) {
  client.print("HTTP/1.1 ");
  client.print(code);
  client.println(code == 200 ? " OK" : (code == 409 ? " Conflict" : " Bad Request"));
  client.println("Content-Type: text/plain");
  client.print("Content-Length: ");
  client.println(strlen(body));
  client.println("Connection: close");
  client.println();
  client.print(body);
}

// No networking or serial output while the wheels are energized.
// A remote STOP cannot interrupt this short blocking pulse.
void executeWheelPulse(int left, int right, unsigned long durationMs) {
  drive(left, right);
  unsigned long started = lastDriveCommand;
  while (millis() - started < durationMs) {
    delay(1);
  }
  stopDrive();
  unsigned long actual = millis() - started;
  Serial.print("PULSE DONE | L="); Serial.print(left);
  Serial.print(" R="); Serial.print(right);
  Serial.print(" | TARGET="); Serial.print(durationMs);
  Serial.print(" ms | ACTUAL="); Serial.print(actual);
  Serial.println(" ms");
}

// ==========================================
// HTTP ROUTES
// ==========================================

void handleRequest(WiFiClient &client, String path) {

  // Motion V2: exact parameter order, bounded local timing.
  if (path.startsWith("/pulse")) {
    const String prefix = "/pulse?left=";
    int r = path.indexOf("&right=", prefix.length());
    int m = r < 0 ? -1 : path.indexOf("&ms=", r + 7);
    int left, right, ms;
    if (!path.startsWith(prefix) || r < 0 || m < 0 ||
        !parsePulseInt(path.substring(prefix.length(), r), left) ||
        !parsePulseInt(path.substring(r + 7, m), right) ||
        !parsePulseInt(path.substring(m + 4), ms) ||
        left < -255 || left > 255 || right < -255 || right > 255 ||
        ms < MIN_PULSE_MS || ms > MAX_PULSE_MS) {
      sendPulseResponse(client, 400, "INVALID PULSE");
      return;
    }
    if (driveActive || liftRunning || WiFi.status() != WL_CONNECTED) {
      stopDrive();
      sendPulseResponse(client, 409, "PULSE DENIED: BUSY OR OFFLINE");
      return;
    }
    executeWheelPulse(left, right, (unsigned long)ms);
    sendPulseResponse(client, 200, "OK");
    return;
  }

  // Wheels
  if (path.startsWith("/drive?")) {
    int left = getIntParam(path, "left", 0);
    int right = getIntParam(path, "right", 0);

    drive(left, right);

    sendResponse(client,
      "DRIVE L=" + String(left) +
      " R=" + String(right));
    return;
  }

  if (path == "/stop") {
    stopDrive();
    sendResponse(client, "DRIVE STOPPED");
    return;
  }

  // Positional crane: legacy /lift?direction=up&ms=400 still works.
  // For a positional servo, ms is ignored; UP/DOWN move to fixed angles.
  if (path.startsWith("/lift?")) {
    if (path.indexOf("direction=stop") >= 0) {
      stopLift();
      sendResponse(client, "LIFT STOP HOLD=" + String(liftAngle));
      return;
    }
    if (path.indexOf("direction=up") >= 0) {
      setLiftTarget(SERVO_LIFT_ANGLE);
      sendResponse(client, "LIFT UP TARGET=" + String(liftTarget));
      return;
    }
    if (path.indexOf("direction=down") >= 0) {
      setLiftTarget(SERVO_PICKUP_ANGLE);
      sendResponse(client, "LIFT DOWN TARGET=" + String(liftTarget));
      return;
    }
    if (path.indexOf("direction=home") >= 0) {
      setLiftTarget(SERVO_HOME_ANGLE);
      sendResponse(client, "LIFT HOME TARGET=" + String(liftTarget));
      return;
    }
    if (path.indexOf("angle=") >= 0) {
      int angle = getIntParam(path, "angle", -1);
      if (setLiftTarget(angle)) {
        sendResponse(client, "LIFT TARGET=" + String(liftTarget));
      } else {
        sendResponse(client, "INVALID ANGLE (65..137)");
      }
      return;
    }
    sendResponse(client, "INVALID LIFT COMMAND");
    return;
  }

  // Electromagnet
  if (path.startsWith("/magnet?")) {
    if (path.indexOf("state=on") >= 0) {
      setMagnet(true);
      sendResponse(client, "MAGNET ON");
      return;
    }

    if (path.indexOf("state=off") >= 0) {
      setMagnet(false);
      sendResponse(client, "MAGNET OFF");
      return;
    }

    sendResponse(client, "INVALID MAGNET STATE");
    return;
  }

  // Emergency mechanical stop
  if (path == "/allstop") {
    stopDrive();
    stopLift();
    // Keep magnet energized if carrying a load
    sendResponse(client, "MOTORS AND LIFT STOPPED");
    return;
  }

  // Status
  if (path == "/status") {
    String status =
      "ROBOT B\n" +
      String("IP=") + WiFi.localIP().toString() + "\n" +
      "LEFT=" + String(currentLeft) + "\n" +
      "RIGHT=" + String(currentRight) + "\n" +
      "LIFT=" + String(liftRunning ? "RUNNING" : "STOP") + "\n" +
      "LIFT_ANGLE=" + String(liftAngle) + "\n" +
      "LIFT_TARGET=" + String(liftTarget) + "\n" +
      "MAGNET=" + String(magnetOn ? "ON" : "OFF");

    sendResponse(client, status);
    return;
  }

  sendResponse(client, "ROBOT B READY");
}

// ==========================================
// SETUP
// ==========================================

void setup() {
  Serial.begin(115200);

  // Motor driver
  pinMode(PWMA, OUTPUT);
  pinMode(AIN1, OUTPUT);
  pinMode(AIN2, OUTPUT);

  pinMode(PWMB, OUTPUT);
  pinMode(BIN1, OUTPUT);
  pinMode(BIN2, OUTPUT);

  pinMode(STBY, OUTPUT);
  digitalWrite(STBY, HIGH);

  stopDrive();

  // Magnet OFF at startup
  digitalWrite(
    MAGNET_PIN,
    MAGNET_ACTIVE_HIGH ? LOW : HIGH
  );
  pinMode(MAGNET_PIN, OUTPUT);
  setMagnet(false);

  // On startup, command 90 degrees. Ensure mechanism can move safely.
  crane.write(SERVO_HOME_ANGLE);
  crane.attach(SERVO_PIN);
  liftAngle = SERVO_HOME_ANGLE;
  liftTarget = SERVO_HOME_ANGLE;
  lastLiftStep = millis();
  liftRunning = false;

  Serial.println("ROBOT B STARTING - MOTION V2");

  // Connect WiFi
bool wifiReady = false;

  for (int attempt = 1; attempt <= 3; attempt++) {

    Serial.println();
    Serial.print("WIFI ATTEMPT ");
    Serial.println(attempt);

    WiFi.disconnect();
    delay(1000);

    Serial.print("Connecting to: ");
    Serial.println(ssid);

    WiFi.begin(ssid, password);

    // Step 1: Wait for WiFi connection
    unsigned long connectStart = millis();

    while (WiFi.status() != WL_CONNECTED &&
           millis() - connectStart < 20000) {
      delay(500);
      Serial.print(".");
    }

    Serial.println();

    if (WiFi.status() != WL_CONNECTED) {
      Serial.println("ERROR: WIFI CONNECTION FAILED");
      continue;
    }

    Serial.println("WiFi associated");

    // Step 2: Wait for DHCP to assign IP
    unsigned long dhcpStart = millis();

    while (WiFi.localIP()[0] == 0 &&
           millis() - dhcpStart < 15000) {
      delay(500);
      Serial.print("#");
    }

    Serial.println();

    // Step 3: Diagnostics
    Serial.print("WiFi Status: ");
    Serial.println(WiFi.status());

    Serial.print("SSID: ");
    Serial.println(WiFi.SSID());

    Serial.print("Signal RSSI: ");
    Serial.println(WiFi.RSSI());

    Serial.print("IP Address: ");
    Serial.println(WiFi.localIP());

    Serial.print("Gateway: ");
    Serial.println(WiFi.gatewayIP());

    if (WiFi.localIP()[0] != 0) {
      wifiReady = true;
      break;
    }

    Serial.println("ERROR: DHCP FAILED");
    Serial.println("Retrying WiFi...");
    delay(2000);
  }

  if (wifiReady) {
    server.begin();

    Serial.println();
    Serial.println("========================");
    Serial.println("ROBOT B SERVER READY");
    Serial.print("IP: ");
    Serial.println(WiFi.localIP());
    Serial.println("========================");

  } else {
    Serial.println();
    Serial.println("WIFI FAILED AFTER 3 ATTEMPTS");
    Serial.println("CHECK NETWORK / WIFI FIRMWARE");

    // Remain stopped until reset
    stopDrive();
    stopLift();

    while (true) {
      delay(1000);
    }
  }
}
// ==========================================
// LOOP
// ==========================================

void loop() {
  updateSafety();

  WiFiClient client = server.available();

  if (client) {
    client.setTimeout(100);

    String request = client.readStringUntil('\n');
    request.trim();

    if (request.startsWith("GET ")) {
      int end = request.indexOf(' ', 4);

      if (end > 4) {
        String path = request.substring(4, end);
        handleRequest(client, path);
      }
    }

    delay(2);
    client.stop();
  }
}
