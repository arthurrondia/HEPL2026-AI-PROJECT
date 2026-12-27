/* Average distance of all VL53L5CX zones, printed on the ST-Link serial port. */
#ifndef AVG_DISTANCE_H
#define AVG_DISTANCE_H

#ifdef __cplusplus
extern "C" {
#endif

/* Initialises the serial port and the sensor, then prints the average distance
   in mm forever, or -1 when it is invalid. Never returns. */
void AvgDistance_Run(void);

#ifdef __cplusplus
}
#endif

#endif /* AVG_DISTANCE_H */
