#include <Arduino.h>
#include <WiFi.h>
#include <esp_camera.h>
#include "camera_stream.h"
#include "wifi_setup.h"

// AI Thinker ESP32-CAM with OV2640. D0..D7 are the camera's Y2..Y9 signals.
static bool startCamera() {
  camera_config_t config = {};
  config.pin_pwdn = 32;
  config.pin_reset = -1;
  config.pin_xclk = 0;
  config.pin_sccb_sda = 26;
  config.pin_sccb_scl = 27;
  config.pin_d0 = 5;
  config.pin_d1 = 18;
  config.pin_d2 = 19;
  config.pin_d3 = 21;
  config.pin_d4 = 36;
  config.pin_d5 = 39;
  config.pin_d6 = 34;
  config.pin_d7 = 35;
  config.pin_vsync = 25;
  config.pin_href = 23;
  config.pin_pclk = 22;
  config.ledc_timer = LEDC_TIMER_0;
  config.ledc_channel = LEDC_CHANNEL_0;
  config.xclk_freq_hz = 20000000;
  config.pixel_format = PIXFORMAT_JPEG;

  const bool psram = psramFound();
  config.frame_size = psram ? FRAMESIZE_SVGA : FRAMESIZE_QVGA;
  config.jpeg_quality = psram ? 12 : 16;
  config.fb_count = psram ? 2 : 1;
  config.fb_location = psram ? CAMERA_FB_IN_PSRAM : CAMERA_FB_IN_DRAM;
  config.grab_mode = psram ? CAMERA_GRAB_LATEST : CAMERA_GRAB_WHEN_EMPTY;
  esp_err_t err = esp_camera_init(&config);
  if (err != ESP_OK) {
    Serial.printf("Camera init failed (0x%x). Check board pinout and camera ribbon, then reset.\n", err);
    return false;
  }
  Serial.println(psram ? "Camera ready: SVGA 800x600" : "Camera ready: QVGA 320x240 (no PSRAM)");
  return true;
}

static bool cameraReady = false;
static bool serverReady = false;
static IPAddress announcedIP;
static uint32_t nextServerTry = 0;

void setup() {
  Serial.begin(115200);
  Serial.println("\nGyeotmal Camera / AI Thinker ESP32-CAM");
  cameraReady = startCamera();
  beginWifiSetup();
}

void loop() {
  serviceWifiSetup();
  IPAddress ip = WiFi.getMode() == WIFI_AP ? WiFi.softAPIP() : WiFi.localIP();
  if (ip == IPAddress() || (WiFi.getMode() != WIFI_AP && WiFi.status() != WL_CONNECTED)) {
    announcedIP = IPAddress();
  } else if (cameraReady) {
    if (!serverReady && static_cast<int32_t>(millis() - nextServerTry) >= 0) {
      serverReady = startStreamServer();
      nextServerTry = millis() + 5000;
    }
    if (serverReady && ip != announcedIP) {
      Serial.printf("Gyeotmal stream: http://%s:81/stream\n", ip.toString().c_str());
      announcedIP = ip;
    }
  }
  delay(10);
}
