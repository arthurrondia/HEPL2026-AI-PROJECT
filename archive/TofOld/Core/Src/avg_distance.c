/*
 * Average distance of all VL53L5CX zones, printed on the ST-Link serial port.
 *
 * The sensor measures its 8x8 = 64 zones 15 times per second. Every
 * PRINT_PERIOD_MS the average of the latest frame is printed. Zones without a
 * valid target are left out, otherwise they would distort the average.
 */
#include "avg_distance.h"

#include <stdio.h>

#include "main.h"
#include "custom_ranging_sensor.h"

#define PRINT_PERIOD_MS   100U  /* time between two lines on the serial port */
#define RANGING_FREQ_HZ   15U   /* 15 Hz is the sensor's maximum in 8x8 mode */
#define TIMING_BUDGET_MS  30U   /* only used by the sensor in autonomous mode */
#define READ_GUARD_MS     50    /* a frame takes ~35 ms to read over I2C: do not
                                   start one just before a line is due */
#define DATA_TIMEOUT_MS   500U  /* older data than this is reported as missing */

static RANGING_SENSOR_Result_t result;
static uint32_t next_print;
static uint32_t last_frame;
static uint32_t valid_zones;
static uint32_t average_mm;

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

  valid_zones = count;
  average_mm = (count > 0U) ? ((sum + (count / 2U)) / count) : 0U;
}

int AvgDistance_Start(void)
{
  RANGING_SENSOR_ProfileConfig_t profile = {0};

  profile.RangingProfile = RS_PROFILE_8x8_CONTINUOUS;
  profile.TimingBudget = TIMING_BUDGET_MS;
  profile.Frequency = RANGING_FREQ_HZ;

  if (CUSTOM_RANGING_SENSOR_ConfigProfile(CUSTOM_VL53L5CX, &profile) != BSP_ERROR_NONE)
  {
    printf("ERROR: sensor configuration failed\r\n");
    return -1;
  }

  /* ASYNC: GetDistance() returns at once when no new frame is available */
  if (CUSTOM_RANGING_SENSOR_Start(CUSTOM_VL53L5CX, RS_MODE_ASYNC_CONTINUOUS) != BSP_ERROR_NONE)
  {
    printf("ERROR: sensor start failed\r\n");
    return -1;
  }

  last_frame = HAL_GetTick();
  next_print = last_frame + PRINT_PERIOD_MS;
  return 0;
}

void AvgDistance_Process(void)
{
  uint32_t now = HAL_GetTick();

  if ((int32_t)(now - next_print) >= 0)
  {
    next_print += PRINT_PERIOD_MS;

    if ((now - last_frame) > DATA_TIMEOUT_MS)
    {
      printf("ERROR: no data from sensor\r\n");
    }
    else if (valid_zones == 0U)
    {
      printf("Average: ---- mm (0/64 zones)\r\n");
    }
    else
    {
      printf("Average: %4lu mm (%lu/%lu zones)\r\n", (unsigned long)average_mm,
             (unsigned long)valid_zones, (unsigned long)result.NumberOfZones);
    }
  }
  else if ((int32_t)(next_print - now) > READ_GUARD_MS)
  {
    if (CUSTOM_RANGING_SENSOR_GetDistance(CUSTOM_VL53L5CX, &result) == BSP_ERROR_NONE)
    {
      last_frame = HAL_GetTick();
      compute_average();
    }
  }
}
