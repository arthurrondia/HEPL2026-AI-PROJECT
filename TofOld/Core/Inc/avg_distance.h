/* Average distance of all VL53L5CX zones, printed on the ST-Link serial port. */
#ifndef AVG_DISTANCE_H
#define AVG_DISTANCE_H

#ifdef __cplusplus
extern "C" {
#endif

/* Starts ranging. Call once, after MX_TOF_Init(). Returns 0 if OK. */
int  AvgDistance_Start(void);

/* Reads the sensor when a frame is ready and prints when due. Call in a loop. */
void AvgDistance_Process(void);

#ifdef __cplusplus
}
#endif

#endif /* AVG_DISTANCE_H */
