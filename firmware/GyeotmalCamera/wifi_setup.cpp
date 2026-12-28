#include "wifi_setup.h"
#include <Arduino.h>
#include <Preferences.h>
#include <WiFi.h>

namespace {
struct Credentials {
  char ssid[33];
  char password[65];
};

enum class Input { command, ssid, password, directPassword };
Input input = Input::command;
Credentials active = {};
Credentials draft = {};
Preferences store;
bool storeReady = false;
bool saveOnConnect = false;
uint32_t lastAttempt = 0;

void connectWifi() {
  WiFi.mode(WIFI_STA);
  WiFi.begin(active.ssid, active.password[0] ? active.password : nullptr);
  lastAttempt = millis();
  Serial.println("Connecting to Wi-Fi. Send SETUP for a router or DIRECT for a camera hotspot.");
}

void acceptLine(const char *line) {
  size_t length = strlen(line);
  switch (input) {
    case Input::command:
      if (strcmp(line, "SETUP") == 0) {
        draft = {};
        input = Input::ssid;
        Serial.println("Enter 2.4 GHz Wi-Fi SSID:");
      } else if (strcmp(line, "DIRECT") == 0) {
        input = Input::directPassword;
        Serial.println("Choose a hotspot password (8-63 ASCII characters):");
      } else {
        Serial.println("Send SETUP for a router or DIRECT for a camera hotspot.");
      }
      break;
    case Input::ssid:
      if (length == 0 || length > 32) {
        Serial.println("SSID must be 1-32 bytes. Enter SSID again:");
        return;
      }
      memcpy(draft.ssid, line, length + 1);
      input = Input::password;
      Serial.println("Enter Wi-Fi password (empty line for an open network):");
      break;
    case Input::password:
      if (length != 0 && (length < 8 || length > 63)) {
        Serial.println("Use 8-63 bytes or an empty line. Enter password again:");
        return;
      }
      memcpy(draft.password, line, length + 1);
      WiFi.disconnect();
      active = draft;
      draft = {};
      saveOnConnect = true;
      input = Input::command;
      connectWifi();
      break;
    case Input::directPassword:
      if (length < 8 || length > 63) {
        Serial.println("Use 8-63 characters. Enter password again:");
        return;
      }
      for (size_t i = 0; i < length; ++i) {
        if (line[i] < ' ' || line[i] > '~') {
          Serial.println("Use printable ASCII characters. Enter password again:");
          return;
        }
      }
      input = Input::command;
      if (!storeReady || !store.putString("directKey", line)) {
        Serial.println("Could not save hotspot settings. Send DIRECT to retry.");
        return;
      }
      Serial.println("Restarting into hotspot mode...");
      Serial.flush();
      ESP.restart();
      break;
  }
}

// Arduino Serial Monitor can send LF, CR or CRLF. Treat CRLF as one line ending,
// including when its bytes arrive in different loop iterations.
void readSetupLines() {
  static char line[65];
  static size_t used = 0;
  static bool overflow = false;
  static bool afterCR = false;
  while (Serial.available()) {
    char ch = static_cast<char>(Serial.read());
    if (ch == '\r' || ch == '\n') {
      if (!(afterCR && ch == '\n')) {
        if (overflow) {
          Serial.println("Line too long. Re-enter this field.");
        } else {
          line[used] = '\0';
          acceptLine(line);
        }
        memset(line, 0, sizeof(line));
        used = 0;
        overflow = false;
      }
      afterCR = ch == '\r';
    } else {
      afterCR = false;
      if (used < sizeof(line) - 1) {
        line[used++] = ch;
      } else {
        overflow = true;
      }
    }
  }
}
}  // namespace

void beginWifiSetup() {
  WiFi.persistent(false);
  WiFi.mode(WIFI_STA);
  WiFi.setSleep(false);
  WiFi.setAutoReconnect(true);
  storeReady = store.begin("gyeotmal", false);
  String key = storeReady ? store.getString("directKey", "") : String();
  if (key.length() >= 8 && key.length() <= 63) {
    const IPAddress ip(192, 168, 4, 1);
    if (WiFi.mode(WIFI_AP) && WiFi.softAPConfig(ip, ip, IPAddress(255, 255, 255, 0)) &&
        WiFi.softAP("Gyeotmal-CAM", key.c_str())) {
      Serial.println("Join Gyeotmal-CAM with your chosen password. Send SETUP for router mode.");
    } else {
      WiFi.mode(WIFI_OFF);
      Serial.println("Hotspot failed. Send DIRECT or SETUP to reconfigure.");
    }
    return;
  }
  if (storeReady && store.getBytesLength("wifi") == sizeof(active) &&
      store.getBytes("wifi", &active, sizeof(active)) == sizeof(active) &&
      active.ssid[0] && active.ssid[32] == '\0' && active.password[64] == '\0') {
    connectWifi();
  } else {
    active = {};
    Serial.println("Send DIRECT for a camera hotspot or SETUP for a router (115200 baud, Newline).");
  }
}

void serviceWifiSetup() {
  readSetupLines();
  if (!active.ssid[0]) {
    return;
  }
  if (WiFi.status() == WL_CONNECTED) {
    if (saveOnConnect && WiFi.SSID() == active.ssid) {
      bool saved = storeReady && store.putBytes("wifi", &active, sizeof(active)) == sizeof(active);
      if (saved && store.isKey("directKey")) {
        saved = store.remove("directKey");
      }
      Serial.println(saved ? "Wi-Fi settings saved." : "Wi-Fi connected; settings could not be saved.");
      saveOnConnect = false;
    }
    lastAttempt = millis();
  } else if (millis() - lastAttempt >= 15000) {
    connectWifi();
  }
}
