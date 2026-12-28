# 곁말 카메라 펌웨어

AI Thinker ESP32-CAM 핀 배열, OV2640 카메라 및 4 MB 플래시 기준입니다. CH340 Micro-B 보드는 USB 업로드와 Wi-Fi 최초 설정에 사용합니다. 영상은 2.4 GHz Wi-Fi로 곁말에 전송합니다. [Espressif 보드별 카메라 핀 배열](https://github.com/espressif/arduino-esp32/blob/3.3.0/libraries/ESP32/examples/Camera/CameraWebServer/camera_pins.h)

## Arduino IDE로 업로드

1. ESP32-CAM을 CH340 업로드 보드에 장착하고 데이터 전송용 USB 케이블로 PC에 연결합니다.
2. Arduino IDE 설정의 **추가 보드 관리자 URL**에 `https://espressif.github.io/arduino-esp32/package_esp32_index.json`을 추가합니다. 보드 관리자에서 **esp32 by Espressif Systems**를 설치합니다. 이 프로젝트의 빌드 기준은 Arduino-ESP32 **2.0.17**입니다.
3. [GyeotmalCamera/GyeotmalCamera.ino](GyeotmalCamera/GyeotmalCamera.ino)를 열고, **AI Thinker ESP32-CAM**과 CH340 포트를 선택한 뒤 **업로드**합니다. 스케치의 모든 탭을 같은 폴더에 두세요.
4. 업로드가 `Connecting…`에서 멈추는 수동 부트 보드는 IO0/BOOT를 누른 채 RST를 눌렀다 놓아 다운로드 모드로 진입합니다. 업로드 완료 후 IO0/BOOT를 해제하고 RST를 눌러 실행합니다.

## 공유기 없이 노트북과 직접 연결

1. 펌웨어 업로드 후 시리얼 모니터를 **115200 baud / Newline**으로 열고 `DIRECT`를 보냅니다.
2. 카메라 Wi-Fi에 사용할 비밀번호(영문·숫자 등 출력 가능한 ASCII 8~63자)를 한 줄로 보냅니다. 보드가 저장 후 재시작합니다.
3. 노트북 또는 Orin의 Wi-Fi 목록에서 **Gyeotmal-CAM**을 선택하고 방금 정한 비밀번호로 접속합니다. 인터넷 연결 없음 표시는 정상입니다.
4. 곁말에 **192.168.4.1**을 입력하고 **연결**을 누릅니다. 영상 주소는 `http://192.168.4.1:81/stream`입니다. 다음 부팅에도 카메라가 같은 Wi-Fi를 엽니다.

## 공유기 또는 노트북 핫스팟에 연결

1. 시리얼 모니터를 **115200 baud**, 줄 끝을 **Newline** 또는 **Both NL & CR**로 설정하고 보드를 리셋합니다.
2. `SETUP`을 전송합니다. 안내에 따라 **Wi-Fi 이름(SSID)**과 **비밀번호**를 각각 한 줄씩 전송합니다. 개인용 2.4 GHz Wi-Fi를 사용하세요. 개방형 네트워크는 비밀번호 입력 단계에서 빈 줄을 보냅니다.
3. 연결되면 보드가 접속 정보를 저장하고 `Gyeotmal stream: http://<보드 IP>:81/stream`을 출력합니다. 같은 LAN의 Orin에서 **곁말 → 카메라 IP 주소 또는 URL**에 이 주소를 붙여 넣고 **연결**을 누릅니다. IP만 입력해도 됩니다.
4. 다음 부팅부터 저장한 네트워크에 자동 접속합니다. 공유기를 바꾸면 `SETUP`을 다시 보냅니다. 전원을 다시 켰을 때 주소가 달라지면 새 주소를 곁말에 입력하세요.

PSRAM이 있으면 800×600 JPEG, 없으면 320×240 JPEG를 전송합니다. 스트림은 한 번에 한 클라이언트가 사용합니다. 브라우저에서 영상을 확인했다면 탭을 닫고 곁말을 연결하세요. `Camera init failed`가 뜨면 보드 핀 배열과 카메라 리본 케이블의 체결 상태를 확인하세요.

## 빌드된 이미지로 최초 설치

펌웨어 배포 ZIP에는 `gyeotmal-camera.factory.bin`이 들어 있습니다. esptool 4.x를 사용할 경우 아래 명령으로 부트로더와 파티션 테이블까지 함께 기록합니다. `COM5`는 실제 CH340 포트로 바꾸세요. 이 전체 이미지를 기록하면 기존 펌웨어와 저장된 Wi-Fi 설정이 덮어써지므로 완료 후 위의 시리얼 설정을 진행합니다.

```sh
python -m esptool --chip esp32 --port COM5 write_flash 0x0 gyeotmal-camera.factory.bin
```

PlatformIO에서는 이 폴더에서 `pio run`으로 같은 대상의 펌웨어를 빌드하고 `pio run -t upload`로 업로드합니다.
