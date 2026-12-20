
#include <WiFiS3.h>

// ===================================================
// ROBOT A - UNO R4 WiFi
// Version 2.0 TEST - Local timed motion / Legacy HTTP compatibility
// ===================================================

// ---------- 1. Wi-Fi ----------
const char* ssid = "YOUR_WIFI_SSID";
const char* password = "YOUR_WIFI_PASSWORD";
WiFiServer server(80);

// ---------- 2. TB6612FNG ----------

const int PWMA = 5;
const int AIN1 = 7;
const int AIN2 = 8;

const int PWMB = 6;
const int BIN1 = 9;
const int BIN2 = 10;

const int STBY = 4;

// Previously calibrated motor directions
const int LEFT_DIR = -1;
const int RIGHT_DIR = -1;

const int DEFAULT_SPEED = 80;

// ---------- 3. Safety / Timing ----------

const unsigned long MOTOR_TIMEOUT_MS = 600;
// Motion Control V2
const unsigned long MIN_PULSE_MS = 20;
const unsigned long MAX_PULSE_MS = 150;
const unsigned long WIFI_RETRY_MS = 15000;
const unsigned long DHCP_TIMEOUT_MS = 20000;
const unsigned long HTTP_TIMEOUT_MS = 350;
const unsigned long HTTP_HEADERS_MAX_MS = 600;
const unsigned long WIFI_STATUS_POLL_MS = 1000;
const unsigned long LED_BLINK_MS = 500;

unsigned long lastCommandTime = 0;
unsigned long lastWiFiAttempt = 0;
unsigned long lastLedToggle = 0;
unsigned long lastWiFiStatusPoll = 0;
unsigned long dhcpWaitStart = 0;

bool motorsRunning = false;
bool wifiReady = false;
bool ledState = false;
bool wifiAttempted = false;
bool waitingForIP = false;

// ===================================================
// 4. Motor Control
// ===================================================

void setMotor(int pwm, int in1, int in2, int speed) {
  speed = constrain(speed, -255, 255);

  if (speed > 0) {
    digitalWrite(in1, HIGH);
    digitalWrite(in2, LOW);
  }
  else if (speed < 0) {
    digitalWrite(in1, LOW);
    digitalWrite(in2, HIGH);
  }
  else {
    digitalWrite(in1, LOW);
    digitalWrite(in2, LOW);
  }

  analogWrite(pwm, abs(speed));
}

void drive(int leftSpeed, int rightSpeed) {
  leftSpeed = constrain(leftSpeed, -255, 255);
  rightSpeed = constrain(rightSpeed, -255, 255);

  setMotor(
    PWMA, AIN1, AIN2,
    leftSpeed * LEFT_DIR
  );

  setMotor(
    PWMB, BIN1, BIN2,
    rightSpeed * RIGHT_DIR
  );

  motorsRunning =
    (leftSpeed != 0 || rightSpeed != 0);

  lastCommandTime = millis();
}

void stopMotors() {
  drive(0, 0);
}

// ---------- Motion Control V2 ----------

bool executePulse(
  int left,
  int right,
  unsigned long durationMs
) {
  // Reject invalid duration.
  if (
    durationMs < MIN_PULSE_MS ||
    durationMs > MAX_PULSE_MS
  ) {
    return false;
  }

  // Never overlap with an existing movement.
  if (motorsRunning) {
    stopMotors();
    return false;
  }

  // Start movement.
  drive(left, right);

  unsigned long started = lastCommandTime;

  // Local timing.
  // No Wi-Fi or HTTP operations during this pulse.
  // Bounded blocking test implementation: remote STOP cannot be
  // processed until this pulse ends (150 ms maximum requested time).
  while (millis() - started < durationMs) {
    delay(1);
  }

  // Stop locally before sending HTTP response.
  stopMotors();

  unsigned long actualMs = millis() - started;

  Serial.print("PULSE DONE | L=");
  Serial.print(left);
  Serial.print(" R=");
  Serial.print(right);
  Serial.print(" | TARGET=");
  Serial.print(durationMs);
  Serial.print(" ms | ACTUAL=");
  Serial.print(actualMs);
  Serial.println(" ms");

  return true;
}

void checkSafety() {
  if (
    motorsRunning &&
    millis() - lastCommandTime >= MOTOR_TIMEOUT_MS
  ) {
    stopMotors();
    Serial.println(
      "SAFETY TIMEOUT - MOTORS STOPPED"
    );
  }
}

// ===================================================
// 5. LED Status
// ===================================================

// LED ON: Wi-Fi ready with valid IP
// LED BLINK: Not ready

void updateStatusLED() {
  if (wifiReady) {
    digitalWrite(LED_BUILTIN, HIGH);
    ledState = true;
    return;
  }

  if (millis() - lastLedToggle >= LED_BLINK_MS) {
    lastLedToggle = millis();
    ledState = !ledState;

    digitalWrite(
      LED_BUILTIN,
      ledState ? HIGH : LOW
    );
  }
}

// ===================================================
// 6. HTTP Command Parser
// ===================================================

bool parseSpeed(String text, int &value) {
  if (text.length() == 0 || text.length() > 4) {
    return false;
  }

  int start = 0;

  if (text[0] == '-') {
    if (text.length() == 1) return false;
    start = 1;
  }

  for (int i = start; i < text.length(); i++) {
    if (!isDigit(text[i])) return false;
  }

  value = text.toInt();

  return value >= -255 && value <= 255;
}

bool handleCommand(String request) {
  if (!request.startsWith("GET ")) {
    return false;
  }

  int firstSpace = request.indexOf(' ');
  int secondSpace = request.indexOf(
    ' ', firstSpace + 1
  );

  if (secondSpace < 0) return false;

  String path = request.substring(
    firstSpace + 1,
    secondSpace
  );

  // Read-only connectivity check (does not refresh motor watchdog).
  if (path == "/status") {
    return true;
  }

  if (path == "/stop") {
    stopMotors();
    return true;
  }

  if (path == "/forward") {
    drive(DEFAULT_SPEED, DEFAULT_SPEED);
    return true;
  }

  if (path == "/backward") {
    drive(-DEFAULT_SPEED, -DEFAULT_SPEED);
    return true;
  }

  if (path == "/left") {
    drive(-DEFAULT_SPEED, DEFAULT_SPEED);
    return true;
  }

  if (path == "/right") {
    drive(DEFAULT_SPEED, -DEFAULT_SPEED);
    return true;
  }
  // ---------- Timed motion endpoint ----------
  // Example: /pulse?left=85&right=-85&ms=70
  if (path.startsWith("/pulse?left=")) {
    const int leftStart = 12;
    int rightStart = path.indexOf("&right=", leftStart);
    if (rightStart < 0) return false;

    int msStart = path.indexOf("&ms=", rightStart + 7);
    if (msStart < 0) return false;

    String leftText = path.substring(leftStart, rightStart);
    String rightText = path.substring(rightStart + 7, msStart);
    String msText = path.substring(msStart + 4);

    int left = 0;
    int right = 0;
    int duration = 0;

    if (!parseSpeed(leftText, left) ||
        !parseSpeed(rightText, right) ||
        !parseSpeed(msText, duration)) {
      return false;
    }

    if (duration < (int)MIN_PULSE_MS ||
        duration > (int)MAX_PULSE_MS) {
      return false;
    }

    return executePulse(left, right, (unsigned long)duration);
  }

  if (path.startsWith("/drive?")) {
    int leftStart = path.indexOf("left=");
    int rightStart = path.indexOf("&right=");

    if (leftStart != 7 || rightStart < 0) {
      return false;
    }

    String leftText = path.substring(
      leftStart + 5,
      rightStart
    );

    String rightText = path.substring(
      rightStart + 7
    );

    int left = 0;
    int right = 0;

    if (
      !parseSpeed(leftText, left) ||
      !parseSpeed(rightText, right)
    ) {
      return false;
    }

    drive(left, right);

    Serial.print("Drive: ");
    Serial.print(left);
    Serial.print(", ");
    Serial.println(right);

    return true;
  }

  return false;
}

// ===================================================
// 7. Wi-Fi Management
// ===================================================

bool hasValidIP() {
  IPAddress ip = WiFi.localIP();

  return (
    ip != IPAddress(0, 0, 0, 0)
  );
}

void connectWiFi() {
  stopMotors();

  wifiReady = false;
  waitingForIP = false;

  lastWiFiAttempt = millis();
  wifiAttempted = true;

  Serial.println("Connecting to Wi-Fi...");

  WiFi.begin(ssid, password);
}

void checkWiFi() {
  unsigned long now = millis();

  // Avoid querying the WiFiS3 coprocessor on every loop iteration.
  // The independent 600 ms motor watchdog still runs every loop.
  if (now - lastWiFiStatusPoll < WIFI_STATUS_POLL_MS) {
    return;
  }
  lastWiFiStatusPoll = now;

  int status = WiFi.status();

  // Connected to Wi-Fi
  if (status == WL_CONNECTED) {

    if (hasValidIP()) {

      if (!wifiReady) {
        stopMotors();

        server.begin();
        wifiReady = true;
        waitingForIP = false;

        Serial.println("Wi-Fi READY!");
        Serial.print("Robot IP: ");
        Serial.println(WiFi.localIP());
        Serial.println("HTTP Server: Port 80");
      }

      return;
    }

    // Connected but waiting for DHCP
    if (!waitingForIP) {
      waitingForIP = true;
      dhcpWaitStart = now;

      Serial.println(
        "Wi-Fi associated, waiting for DHCP IP..."
      );
    }

    if (now - dhcpWaitStart >= DHCP_TIMEOUT_MS) {
      Serial.println(
        "DHCP timeout - no valid IP"
      );

      stopMotors();
      wifiReady = false;
      waitingForIP = false;

      // Start another connection attempt
      // after the retry interval.
      WiFi.disconnect();
      lastWiFiAttempt = now;
    }

    return;
  }

  // Wi-Fi disconnected
  if (wifiReady) {
    stopMotors();
    wifiReady = false;

    Serial.println(
      "Wi-Fi disconnected - MOTORS STOPPED"
    );
  }

  waitingForIP = false;

  if (
    !wifiAttempted ||
    now - lastWiFiAttempt >= WIFI_RETRY_MS
  ) {
    connectWiFi();
  }
}

// ===================================================
// 8. Setup
// ===================================================

void setup() {
  Serial.begin(9600);

  // No while(!Serial).
  // Works without computer USB connection.

  pinMode(LED_BUILTIN, OUTPUT);
  digitalWrite(LED_BUILTIN, LOW);

  pinMode(PWMA, OUTPUT);
  pinMode(AIN1, OUTPUT);
  pinMode(AIN2, OUTPUT);

  pinMode(PWMB, OUTPUT);
  pinMode(BIN1, OUTPUT);
  pinMode(BIN2, OUTPUT);

  pinMode(STBY, OUTPUT);

  digitalWrite(STBY, LOW);
  stopMotors();
  digitalWrite(STBY, HIGH);

  Serial.println();
  Serial.println("============================");
  Serial.println("ROBOT A - WiFi Controller");
  Serial.println("UNO R4 WiFi - Version 2.0 TEST");
  Serial.println("============================");

  connectWiFi();
}

// ===================================================
// 9. Main Loop
// ===================================================

void loop() {
  checkSafety();
  checkWiFi();
  updateStatusLED();

  if (!wifiReady) {
    return;
  }

  WiFiClient client = server.available();

  if (!client) {
    return;
  }

  client.setTimeout(HTTP_TIMEOUT_MS);

  unsigned long start = millis();

  while (
    client.connected() &&
    !client.available() &&
    millis() - start < HTTP_TIMEOUT_MS
  ) {
    checkSafety();
  }

  if (!client.available()) {
    client.stop();
    return;
  }

  String request = client.readStringUntil('\n');
  request.trim();

  // Consume all HTTP request headers before closing the socket.
  // Closing with unread incoming bytes can result in TCP reset / RemoteDisconnected.
  bool headersComplete = false;
  unsigned long headerStart = millis();
  while (client.connected() && millis() - headerStart < HTTP_HEADERS_MAX_MS) {
    checkSafety();
    if (!client.available()) {
      continue;
    }
    String header = client.readStringUntil('\n');
    header.trim();
    if (header.length() == 0) {
      headersComplete = true;
      break;
    }
  }

  if (!headersComplete) {
    client.stop();
    return;  // Fail closed: never execute an incomplete HTTP request.
  }

  checkSafety();
  bool valid = handleCommand(request);

  // Complete, length-delimited response; flush before closing.
  const char* body = valid ? "OK" : "Invalid command";
  client.println(valid ? "HTTP/1.1 200 OK" : "HTTP/1.1 400 Bad Request");
  client.println("Content-Type: text/plain");
  client.print("Content-Length: ");
  client.println(strlen(body));
  client.println("Connection: close");
  client.println();
  client.print(body);
  client.flush();
  delay(10);
  client.stop();

  checkSafety();
}
