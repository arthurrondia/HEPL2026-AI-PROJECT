/*
 * Average distance of all VL53L5CX zones, printed on the ST-Link serial port.
 *
 * The sensor measures its 8x8 = 64 zones 15 times per second. Every
 * PRINT_PERIOD_MS one line is printed with only a number: the average of the
 * latest frame in mm, or -1 when there is no valid measurement. Zones without a
 * valid target are left out, otherwise they would distort the average.
 */
#include "avg_distance.h"

#include <stdio.h>

#include "main.h"
#include "custom_ranging_sensor.h"
#include "stm32f4xx_nucleo.h"

#define PRINT_PERIOD_MS   100U  /* time between two lines on the serial port */
#define RANGING_FREQ_HZ   15U   /* 15 Hz is the sensor's maximum in 8x8 mode */
#define TIMING_BUDGET_MS  30U   /* only used by the sensor in autonomous mode */
#define READ_GUARD_MS     50    /* a frame takes ~35 ms to read over I2C: do not
                                   start one just before a line is due */
#define DATA_TIMEOUT_MS   200U  /* older data than this is invalid */
#define INVALID_DISTANCE  (-1)

static RANGING_SENSOR_Result_t result;
static uint32_t next_print;
static uint32_t last_frame;
static int32_t average_mm = INVALID_DISTANCE;

static void compute_average(void)
{
  uint32_t sum = 0;
  uint32_t count = 0;

  for (uint32_t i = 0; i < result.NumberOfZones; i++)
  {
    /* Status 0 means the measurement of this zone is valid */
    if ((result.ZoneResult[i].NumberOfTargets > 0U) && (result.ZoneResult[i].Status[0] == 0U))
    {
      /* The sensor can report slightly negative distances at contact */
      int32_t distance = (int32_t)result.ZoneResult[i].Distance[0];

      sum += (distance > 0) ? (uint32_t)distance : 0U;
      count++;
    }
  }

  average_mm = (count > 0U) ? (int32_t)((sum + (count / 2U)) / count) : INVALID_DISTANCE;
}

/* Returns 1 if the sensor is ranging, 0 if it could not be started */
static int start_sensor(void)
{
  RANGING_SENSOR_ProfileConfig_t profile = {0};

  profile.RangingProfile = RS_PROFILE_8x8_CONTINUOUS;
  profile.TimingBudget = TIMING_BUDGET_MS;
  profile.Frequency = RANGING_FREQ_HZ;

  /* ASYNC: GetDistance() returns at once when no new frame is available */
  return (CUSTOM_RANGING_SENSOR_Init(CUSTOM_VL53L5CX) == BSP_ERROR_NONE) &&
         (CUSTOM_RANGING_SENSOR_ConfigProfile(CUSTOM_VL53L5CX, &profile) == BSP_ERROR_NONE) &&
         (CUSTOM_RANGING_SENSOR_Start(CUSTOM_VL53L5CX, RS_MODE_ASYNC_CONTINUOUS) == BSP_ERROR_NONE);
}

void AvgDistance_Run(void)
{
  int sensor_ok;

  BSP_COM_Init(COM1);
  sensor_ok = start_sensor();

  last_frame = HAL_GetTick();
  next_print = last_frame + PRINT_PERIOD_MS;

  while (1)
  {
    uint32_t now = HAL_GetTick();

    if ((int32_t)(now - next_print) >= 0)
    {
      next_print += PRINT_PERIOD_MS;

      if ((now - last_frame) > DATA_TIMEOUT_MS)
      {
        average_mm = INVALID_DISTANCE;
      }
      printf("%ld\r\n", (long)average_mm);
    }
    else if (sensor_ok && ((int32_t)(next_print - now) > READ_GUARD_MS))
    {
      if (CUSTOM_RANGING_SENSOR_GetDistance(CUSTOM_VL53L5CX, &result) == BSP_ERROR_NONE)
      {
        last_frame = HAL_GetTick();
        compute_average();
      }
    }
  }
}
