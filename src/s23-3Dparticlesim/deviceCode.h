// All rights reserved by the authors
#pragma once

#include <owl/owl.h>
#include <owl/common/math/vec.h>
#include <cuda_runtime.h>

#include <owl/common/math/AffineSpace.h>
#include <owl/common/math/random.h>

#include <stdlib.h>
#include <stdio.h>
#include <iostream>
#include <fstream>
#include <string>
#include <sstream>
#include <random>
#include <ctime>
#include <chrono>
#include <algorithm>
#include <set>
#include <iomanip>
#include <ios>
#include <numeric>
#include <utility>
#include <cstdlib>
#include <vector>
#include <queue>
#include <assert.h>

#include "Materials.h"

using namespace owl;
using namespace std;

#define FLOAT_MAX 3.402823466e+38
#define FLOAT_MIN 1.175494351e-38
#define NUM_SAMPLES_PER_PIXEL 16
#define GRAVITY -9.81
#define BOUNCE_COEF 0.1
#define DIM 3
// #define NUM_PARTICLES 8192 //add makefile option

namespace owl {

  // ==================================================================
  /* the raw geometric shape of a sphere, without material - this is
     what goes into intersection and bounds programs */
  // ==================================================================
  struct Particle{
    vec3f center;
    vec3f velocity;
    float radius;
    float mass; 
  };


  // ==================================================================
  /* the three actual "Geoms" that each consist of multiple prims of
     same type (this is what optix6 would have called the "geometry
     instance" */
  // ==================================================================

  struct ParticlesGeom {
    Particle *particles;
    float stiffness {8e3};  
    float restitution_coef {0.5};
  };
 
  struct RayGenData_cd
  {
    Particle *particles;
    OptixTraversableHandle world;
  };

  struct MyGlobals 
  {	
    vec3f *new_accelerations; //should be renamed to force
#if COUNT_COLLISIONS==1
    int *col_count;
    // int *aabb_count;
#endif
  };

#if RENDER==1
  struct RayGenData_img
  {
    uint32_t *img_buffer;
    vec2i  fbSize;
    OptixTraversableHandle world;

    struct {
      vec3f origin;
      vec3f lower_left_corner;
      vec3f horizontal;
      vec3f vertical;
    } camera;
  };
  struct MissProgData
  {
    /* nothing in this example */
  };
#endif

}
