#include "camera_stream.h"
#include <Arduino.h>
#include <WiFi.h>
#include <esp_camera.h>
#include <esp_http_server.h>

// The desktop reader expects a Content-Length on each JPEG part.
static constexpr char boundary[] = "gyeotmal-frame";

static esp_err_t streamFrames(httpd_req_t *request) {
  char contentType[80];
  snprintf(contentType, sizeof(contentType), "multipart/x-mixed-replace; boundary=%s", boundary);
  httpd_resp_set_type(request, contentType);
  httpd_resp_set_hdr(request, "Cache-Control", "no-store");
  // A connected HTTP client can use either the station or SoftAP interface.
  while (true) {
    camera_fb_t *frame = esp_camera_fb_get();
    if (!frame) {
      Serial.println("Frame capture failed; closing client.");
      return ESP_FAIL;
    }
    char header[100];
    int length = snprintf(header, sizeof(header),
                          "--%s\r\nContent-Type: image/jpeg\r\nContent-Length: %u\r\n\r\n",
                          boundary, static_cast<unsigned>(frame->len));
    esp_err_t err = httpd_resp_send_chunk(request, header, length);
    if (err == ESP_OK) {
      err = httpd_resp_send_chunk(request, reinterpret_cast<const char *>(frame->buf), frame->len);
    }
    esp_camera_fb_return(frame);
    if (err != ESP_OK || httpd_resp_send_chunk(request, "\r\n", 2) != ESP_OK) {
      return ESP_FAIL;
    }
    delay(50);
  }
}

bool startStreamServer() {
  httpd_config_t config = HTTPD_DEFAULT_CONFIG();
  config.server_port = 81;
  config.send_wait_timeout = 3;
  httpd_handle_t server = nullptr;
  httpd_uri_t route = {};
  route.uri = "/stream";
  route.method = HTTP_GET;
  route.handler = streamFrames;
  esp_err_t err = httpd_start(&server, &config);
  if (err == ESP_OK) {
    err = httpd_register_uri_handler(server, &route);
    if (err != ESP_OK) {
      httpd_stop(server);
    }
  }
  if (err != ESP_OK) {
    Serial.printf("Stream server failed (0x%x); retrying.\n", err);
  }
  return err == ESP_OK;
}
