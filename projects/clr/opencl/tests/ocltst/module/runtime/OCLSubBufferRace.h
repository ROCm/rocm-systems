/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef _OCL_SUB_BUFFER_RACE_H_
#define _OCL_SUB_BUFFER_RACE_H_

#include "OCLTestImp.h"

class OCLSubBufferRace : public OCLTestImp {
 public:
  OCLSubBufferRace();
  virtual ~OCLSubBufferRace();

 public:
  virtual void open(unsigned int test, char* units, double& conversion, unsigned int deviceID);
  virtual void run(void);
  virtual unsigned int close(void);
};

#endif  // _OCL_SUB_BUFFER_RACE_H_
