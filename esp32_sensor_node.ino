/*
  ESP32 sensor node for the predictive maintenance rig.
  Sensors : MPU6050 (vibration, I2C 0x68), INA219 (motor current, I2C 0x40), DS18B20 (temperature)
  Wiring  : ESP32 3V3 -> MPU6050 VCC, INA219 VCC, DS18B20 VCC (red)
            ESP32 GND -> all grounds (and the motor supply GND)
            ESP32 GPIO21 (SDA) -> MPU6050 SDA + INA219 SDA
            ESP32 GPIO22 (SCL) -> MPU6050 SCL + INA219 SCL
            DS18B20 data (yellow) -> GPIO4, with a 4.7k resistor between data and 3V3
            Motor + supply: 12V adapter (+) -> INA219 VIN+ ; INA219 VIN- -> motor (+) ; motor (-) -> adapter (-)
  Libraries (Arduino Library Manager): Adafruit INA219, OneWire, DallasTemperature
  Board   : "ESP32 Dev Module". Serial monitor at 115200 baud.
  Output  : one line about twice per second:
            DATA,rms_x,rms_y,rms_z,peak,crest,current_a,temp_c      (vibration values in g)
*/
#include <Wire.h>
#include <Adafruit_INA219.h>
#include <OneWire.h>
#include <DallasTemperature.h>

#define MPU_ADDR 0x68
#define ONE_WIRE_PIN 4

const int N = 256;                    // samples per window (about 0.5 s)
const unsigned long DT_US = 2000;     // 500 Hz sampling
float ax[N], ay[N], az[N];

Adafruit_INA219 ina;
OneWire oneWire(ONE_WIRE_PIN);
DallasTemperature ds(&oneWire);
float tempC = NAN;
unsigned long lastTemp = 0;

void mpuWrite(uint8_t reg, uint8_t val) {
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(reg);
  Wire.write(val);
  Wire.endTransmission(true);
}

bool readAccel(float &x, float &y, float &z) {
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(0x3B);
  if (Wire.endTransmission(false) != 0) return false;
  if (Wire.requestFrom((uint8_t)MPU_ADDR, (uint8_t)6) != 6) return false;
  uint8_t xh = Wire.read(), xl = Wire.read();
  uint8_t yh = Wire.read(), yl = Wire.read();
  uint8_t zh = Wire.read(), zl = Wire.read();
  x = (int16_t)((xh << 8) | xl) / 8192.0f;   // +-4 g range
  y = (int16_t)((yh << 8) | yl) / 8192.0f;
  z = (int16_t)((zh << 8) | zl) / 8192.0f;
  return true;
}

void setup() {
  Serial.begin(115200);
  Wire.begin(21, 22);
  Wire.setClock(400000);
  mpuWrite(0x6B, 0x00);   // wake up MPU6050
  mpuWrite(0x1C, 0x08);   // accel range +-4 g
  mpuWrite(0x1A, 0x01);   // low-pass filter ~184 Hz
  if (!ina.begin()) Serial.println("ERROR: INA219 not found (check wiring)");
  ds.begin();
  ds.setResolution(9);
  ds.setWaitForConversion(false);
  ds.requestTemperatures();
  delay(200);
}

void loop() {
  // 1) collect one window of accelerometer samples at ~500 Hz
  for (int i = 0; i < N; i++) {
    unsigned long t0 = micros();
    float x = 0, y = 0, z = 0;
    readAccel(x, y, z);
    ax[i] = x; ay[i] = y; az[i] = z;
    while (micros() - t0 < DT_US) { }
  }

  // 2) remove gravity/offset (subtract the mean), then compute RMS and peak
  float mx = 0, my = 0, mz = 0;
  for (int i = 0; i < N; i++) { mx += ax[i]; my += ay[i]; mz += az[i]; }
  mx /= N; my /= N; mz /= N;
  float sx = 0, sy = 0, sz = 0, peak = 0;
  for (int i = 0; i < N; i++) {
    float dx = ax[i] - mx, dy = ay[i] - my, dz = az[i] - mz;
    sx += dx * dx; sy += dy * dy; sz += dz * dz;
    float mag = sqrtf(dx * dx + dy * dy + dz * dz);
    if (mag > peak) peak = mag;
  }
  float rx = sqrtf(sx / N), ry = sqrtf(sy / N), rz = sqrtf(sz / N);
  float rmsTotal = sqrtf(rx * rx + ry * ry + rz * rz);
  float crest = rmsTotal > 1e-6 ? peak / rmsTotal : 0;

  // 3) motor current (average of 10 readings) and temperature (refresh every 2 s)
  float cur = 0;
  for (int i = 0; i < 10; i++) { cur += ina.getCurrent_mA(); delay(2); }
  cur = cur / 10.0f / 1000.0f;
  if (millis() - lastTemp > 2000) {
    float t = ds.getTempCByIndex(0);
    if (t > -100) tempC = t;
    ds.requestTemperatures();
    lastTemp = millis();
  }

  Serial.printf("DATA,%.4f,%.4f,%.4f,%.4f,%.3f,%.4f,%.2f\n", rx, ry, rz, peak, crest, cur, tempC);
}
