// All rights reserved by the authors

#include "deviceCode.h"
#include <optix_device.h>

using namespace owl;

__constant__ MyGlobals optixLaunchParams;


// ==================================================================
// bounding box programs 
// ==================================================================
template<typename ParticlesGeomType>
inline __device__ void boundsProg(const void *geomData,
                                  box3f &primBounds,
                                  const int primID)
{
  const ParticlesGeomType &self = *(const ParticlesGeomType*)geomData;
  const Particle particle_ = self.particles[primID];
  primBounds = box3f()
    .extend(particle_.center - 2*particle_.radius)
    .extend(particle_.center + 2*particle_.radius);	
}

OPTIX_BOUNDS_PROGRAM(Particles)(const void  *geomData,
  box3f       &primBounds,
  const int    primID)
{ boundsProg<ParticlesGeom>(geomData,primBounds,primID); }



// ==================================================================
///collision detection
// intersect programs 
OPTIX_INTERSECT_PROGRAM(Particles_cd)()
{ 
  //index of the sphere that is hit by the ray
  const int primID = optixGetPrimitiveIndex();  //j(taichi)
  int queryID = optixGetLaunchIndex().x;  //i(taichi)  //ray thread index - index of a query point

  //particles are colliding
#if COUNT_COLLISIONS==1
    optixLaunchParams.aabb_count[queryID]++;
#endif

  const ParticlesGeom &selfs = owl::getProgramData<ParticlesGeom>();
  Particle hit_prim = selfs.particles[primID];
  // Particle query_prim = selfs.particles[queryID];
  Particle &query_prim = owl::getPRD<Particle>();

  vec3f diff_vector = hit_prim.center - query_prim.center;
  float distance_square = (diff_vector.x*diff_vector.x) 
                                    + (diff_vector.y*diff_vector.y)
                                     + (diff_vector.z*diff_vector.z);
  float distance = owl::common::sqrt(distance_square);
  float delta = -distance + hit_prim.radius + query_prim.radius;

  //queryID particle is detecting the collision with primID particle
  //if primID particle will also detect the collision
  //then only smallest id of them should process the collision
  //i detected the collision and 
  //i am smaller (to avoid duplicate when both find collision)
    //or (i'm not smaller and ) other wont detect collision
    float criteria_other = 2.f*query_prim.radius - distance;
    float current_criteria = 2.f*hit_prim.radius - distance;
  if ((current_criteria > 0) && (delta > 0) && ((queryID < primID) || (criteria_other < 0))) {
  //particles are colliding
#if COUNT_COLLISIONS==1
    optixLaunchParams.col_count[queryID]++;
#endif    // printf("%d %d %f %f %f %f %f %f %f %f %f %f\n", queryID, primID, 
    // query_prim.center.x, query_prim.center.y, query_prim.radius,
    // hit_prim.center.x, hit_prim.center.y, hit_prim.radius, 
    // delta, distance, current_criteria, criteria_other); 
    
    //particles are colliding
    
    // printf("%d %d %f %f %f %f %f %f %f %f %f %f %f %f %d %d\n", queryID, primID, 
    // query_prim.center.x, query_prim.center.y, query_prim.radius,
    // hit_prim.center.x, hit_prim.center.y, hit_prim.radius, 
    // rad_sum, rad_sum_square, distance, distance_square, 
    // 4.f*query_prim.radius*query_prim.radius, 4.f*query_prim.radius*query_prim.radius - distance_square, v1, v2);

    

    vec3f normal = diff_vector/ distance;
    vec3f f1 = normal * delta * selfs.stiffness;
    
    //Damping force
    float combined_mass = (hit_prim.mass * query_prim.mass)
                            /(hit_prim.mass + query_prim.mass);
    float C = selfs.restitution_coef
              * owl::common::sqrt(selfs.stiffness * combined_mass);
    vec3f sub_vel = (hit_prim.velocity - query_prim.velocity) * normal;
    vec3f f2 = C * sub_vel * normal;
    
    //update forces 
    vec3f diff_f = f2 - f1;
    
    // vec3f query_diff = diff_f/query_prim.mass;
    atomicAdd(&optixLaunchParams.new_accelerations[queryID].x, diff_f.x);
    atomicAdd(&optixLaunchParams.new_accelerations[queryID].y, diff_f.y);
    atomicAdd(&optixLaunchParams.new_accelerations[queryID].z, diff_f.z);
    
    // vec3f hit_diff = -diff_f/hit_prim.mass;
    atomicAdd(&optixLaunchParams.new_accelerations[primID].x, -diff_f.x);
    atomicAdd(&optixLaunchParams.new_accelerations[primID].y, -diff_f.y);
    atomicAdd(&optixLaunchParams.new_accelerations[primID].z, -diff_f.z);    
  }

}	


OPTIX_RAYGEN_PROGRAM(rayGen_cd)()
{
  //casting a ray from the center of every sphere
  int queryID = optixGetLaunchIndex().x;
  
  const RayGenData_cd &rayData_cd = owl::getProgramData<RayGenData_cd>();
  Particle query = rayData_cd.particles[queryID];
  owl::Ray ray(query.center /*ray origin*/, 
              vec3f(0,0,1)/*ray direction*/, 
              0, 
              1.e-16f /*ray length (also tmax)*/);
  owl::traceRay(rayData_cd.world, ray, query,  OPTIX_RAY_FLAG_DISABLE_CLOSESTHIT);

}

#if RENDER==1
// ======================================================================== //
///////////rendering
OPTIX_INTERSECT_PROGRAM(Particles_img)()
{
  const int primID = optixGetPrimitiveIndex();
  const auto cent
    = owl::getProgramData<ParticlesGeom>().particles[primID].center;
  const auto radius
    = owl::getProgramData<ParticlesGeom>().particles[primID].radius;

  const vec3f org  = optixGetObjectRayOrigin();
  const vec3f dir  = optixGetObjectRayDirection();
  float hit_t      = optixGetRayTmax();
  const float tmin = optixGetRayTmin();

  const vec3f oc = org - cent;//org is vec3f, center is vec3f
  const float a = dot(dir,dir);
  const float b = dot(oc, dir);
  const float c = dot(oc, oc) - radius * radius;
  const float discriminant = b * b - a * c;
  
  if (discriminant < 0.f) return;

  {
    float temp = (-b - sqrtf(discriminant)) / a;
    if (temp < hit_t && temp > tmin) 
      hit_t = temp;
  }
      
  {
    float temp = (-b + sqrtf(discriminant)) / a;
    if (temp < hit_t && temp > tmin) 
      hit_t = temp;
  }
  if (hit_t < optixGetRayTmax()) {
    optixReportIntersection(hit_t, 0);
  }
}

// plumbing for closest hit
OPTIX_CLOSEST_HIT_PROGRAM(Particles_img)()
{
  const int primID = optixGetPrimitiveIndex();
  // const auto center
  //   = owl::getProgramData<ParticlesGeom>().centers[primID];
  const auto cent
    = owl::getProgramData<ParticlesGeom>().particles[primID].center;
  const auto material = Lambertian{vec3f(255.0/256.0, 153.0/256.0 , 1 / (float)NUM_PARTICLES)}; 

  // const auto material = Lambertian{vec3f((primID+1) / 2.0 * NUM_PARTICLES, 0.65 , (primID-1) / (float)NUM_PARTICLES)}; 
  
  PerRayData &prd = owl::getPRD<PerRayData>();

  const vec3f org  = optixGetWorldRayOrigin();
  const vec3f dir  = optixGetWorldRayDirection();
  const float hit_t = optixGetRayTmax();
  const vec3f hit_P = org + hit_t * dir;
  const vec3f N     = hit_P-cent;

  prd.out.scatterEvent
    = scatter(material,
              hit_P,N,//ray,
              prd)
    ? rayGotBounced
    : rayGotCancelled;
}

// miss and raygen

inline __device__
vec3f missColor(const Ray &ray)
{
  const vec2i pixelID = owl::getLaunchIndex();

  const vec3f rayDir = normalize(ray.direction);
  const float t = 0.5f*(rayDir.y + 1.0f);
  // const vec3f c = (1.0f - t)*vec3f(1.0f, 1.0f, 1.0f) + t * vec3f(0.5f, 0.7f, 1.0f);
  const vec3f c (0.5, 0.5, 0.5);
  return c;
}

OPTIX_MISS_PROGRAM(miss)()
{
  PerRayData &prd = owl::getPRD<PerRayData>();
  prd.out.scatterEvent = rayDidntHitAnything;
}

inline __device__
vec3f tracePath(const RayGenData_img &self,
                owl::Ray &ray, PerRayData &prd)
{
  vec3f attenuation = 1.f;
  
  /* iterative version of recursion, up to depth 50 */
  for (int depth=0;depth<30;depth++) {
    owl::traceRay(/*accel to trace against*/self.world,
                  /*the ray to trace*/ ray,
                  /*prd*/prd);
    
    if (prd.out.scatterEvent == rayDidntHitAnything)
      /* ray got 'lost' to the environment - 'light' it with miss
         shader */
      return attenuation * missColor(ray);
    else if (prd.out.scatterEvent == rayGotCancelled)
      return vec3f(0.f);

    else { // ray is still alive, and got properly bounced
      attenuation *= prd.out.attenuation;
      ray = owl::Ray(/* origin   : */ prd.out.scattered_origin,
                     /* direction: */ prd.out.scattered_direction,
                     /* tmin     : */ 1e-3f,
                     /* tmax     : */ 1e10f);
    }
  }
  // recursion did not terminate - cancel it
  return vec3f(0.f);
}

OPTIX_RAYGEN_PROGRAM(rayGen_img)()
{
  const RayGenData_img &self = owl::getProgramData<RayGenData_img>();
  const vec2i pixelID = owl::getLaunchIndex();
  
  const int pixelIdx = pixelID.x+self.fbSize.x*(self.fbSize.y-1-pixelID.y);

  // if(pixelIdx == 0) printf("here\n");
  PerRayData prd;
  prd.random.init(pixelID.x,pixelID.y);
  
  vec3f color = 0.f;
  for (int sampleID=0;sampleID<NUM_SAMPLES_PER_PIXEL;sampleID++) {
    owl::Ray ray;
    
    const vec2f pixelSample(prd.random(),prd.random());
    const vec2f screen
      = (vec2f(pixelID)+pixelSample)
      / vec2f(self.fbSize);
    const vec3f origin = self.camera.origin // + lens_offset
      ;
    const vec3f direction
      = self.camera.lower_left_corner
      + screen.u * self.camera.horizontal
      + screen.v * self.camera.vertical
      - self.camera.origin;
  
    ray.origin = origin;
    ray.direction = direction;

    color += tracePath(self, ray, prd);
  }
    
  self.img_buffer[pixelIdx]
    = owl::make_rgba(color * (1.f / NUM_SAMPLES_PER_PIXEL));
}

#endif