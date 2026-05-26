// All rights reserved by the authors

// public owl API
#include <owl/owl.h>
#include <owl/DeviceMemory.h>   
#include "deviceCode.h"  

#include <random>
#include <fstream>

// external helper stuff for image output
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb/stb_image_write.h"

extern "C" char deviceCode_ptx[];

__global__
void update(float dt, float angle, vec3f *new_as, vec3f *old_as, Particle *d_particles)
{
  int id = blockIdx.x*blockDim.x + threadIdx.x;
  if (id < NUM_PARTICLES) 
  {
    vec3f new_a = new_as[id]/d_particles[id].mass;
    new_as[id] = vec3f(-GRAVITY*d_particles[id].mass*sin(angle), 0.f,
                        GRAVITY*d_particles[id].mass*cos(angle));
    vec3f old_a = old_as[id]; 
    old_as[id] = new_a; 

    vec3f vel = d_particles[id].velocity + (new_a + old_a)* dt / 2.f;
    vec3f pos = d_particles[id].center + vel * dt + 0.5f * new_a * dt * dt;

    //Velocity damping
    float radius = d_particles[id].radius;
    if (pos.z - radius < 0)
    {
      pos.z = radius;
      vel.z *= -BOUNCE_COEF;
    } else if (pos.z + radius - BOX_WIDTH > 0)
    {
      pos.z = BOX_WIDTH - radius;
      vel.z *= -BOUNCE_COEF;
    }

    if (pos.y - radius < 0)
    {
      pos.y = radius;
      vel.y *= -BOUNCE_COEF;
    } 
    else if (pos.y + radius -BOX_WIDTH > 0)
    {
      pos.y = BOX_WIDTH - radius;
      vel.y *= -BOUNCE_COEF;
    }

    if (pos.x - radius < 0)
    {
      pos.x = radius;
      vel.x *= -BOUNCE_COEF;
    } else if (pos.x + radius - BOX_WIDTH > 0)
    {
      pos.x = BOX_WIDTH - radius;
      vel.x *= -BOUNCE_COEF;
    }

    d_particles[id].center = pos;
    d_particles[id].velocity = vel;

  }

}

uint expandBits(uint v)
{ 
    v = (v * 0x00010001u) & 0xFF0000FFu;
    v = (v * 0x00000101u) & 0x0F00F00Fu;
    v = (v * 0x00000011u) & 0xC30C30C3u;
    v = (v * 0x00000005u) & 0x49249249u;
    return v;
}

int main(int ac, char **argv)
{
  std::string line;
  std::ifstream myfile;
	myfile.open(argv[1]);
  if(!myfile.is_open())
  {
    perror("Error open");
    exit(EXIT_FAILURE);
  }
  
  vector<Particle> h_particles;
  priority_queue<pair<uint, uint> > morton_ids;
  uint particle_id = 0;

  while(getline(myfile, line) && particle_id < NUM_PARTICLES) 
	{
    std::vector<float> vect;
	  std::stringstream ss(line);
	  float i;
	  while (ss >> i)
	  {
      vect.push_back(i);
      if (ss.peek() == ' ')
          ss.ignore();
	  }
    h_particles.push_back(Particle{
                        vec3f(vect[0],vect[1], vect[2]),
                        vec3f(0.f), //velocity
                        vect[3],  //radius
                        vect[4]  //mass
                        });  

    float x = min(max(vect[0] * 1024.0f, 0.0f), 1023.0f);
    float y = min(max(vect[1] * 1024.0f, 0.0f), 1023.0f);
    float z = min(max(vect[2] * 1024.0f, 0.0f), 1023.0f);
    unsigned int xx = expandBits((unsigned int)x);
    unsigned int yy = expandBits((unsigned int)y);
    unsigned int zz = expandBits((unsigned int)z);
    uint m_code = xx*4 + yy *2 + zz;
    morton_ids.push(make_pair(m_code,particle_id));
    particle_id++;
	}	

  assert(h_particles.size() == NUM_PARTICLES);
  cout<<"Reading input complete\n";

  {
    vector<Particle> sorted_particles;
    while (!morton_ids.empty()) 
    {
      int index = morton_ids.top().second;
      sorted_particles.push_back(h_particles[index]);
      morton_ids.pop();
    }
    h_particles = sorted_particles;
  }
  assert(h_particles.size() == NUM_PARTICLES);
  cout<<"Sorting complete\n";

  vector<vec3f> accelerations(NUM_PARTICLES, vec3f(0.f));

  //change to user input if need be
  int num_frames = atoi(argv[2]);
  int iterations_per_frame = 800;
  float dt = 0.00005;
  float inv_dt = 20000; //1/dt
  float angular_speed = 3.14*0.25; //radians per sec

  float stiffness = 8e3; 
  float resti_coef = 0.5;
  float subpart =  (float)M_PI / std::log(resti_coef);  
  float restitution_coef = 2.f * (1.f / owl::common::sqrt(1.f + (subpart*subpart))) ;
  
  const vec2i fbSize_cd(NUM_PARTICLES,1); 

#if RENDER==1
  const vec2i fbSize(1024,1024);
  vec3f lookFrom (-0.7,1,-0.7);//set to lookat for 2d
  const vec3f lookAt(0.5, 0.5, 0.5);
  const vec3f lookUp(0.f,1.f, 0.f);
  const float fovy = 60.f;
#endif
  
  //init owl
  OWLContext context = owlContextCreate(nullptr,1);
  OWLModule  module  = owlModuleCreate(context,deviceCode_ptx);

  OWLVarDecl ParticlesGeomVars[] = {
    { "particles",  OWL_BUFPTR,  OWL_OFFSETOF(ParticlesGeom,particles)},
    { "stiffness",    OWL_FLOAT,   OWL_OFFSETOF(ParticlesGeom, stiffness)},
    { "restitution_coef",OWL_FLOAT,OWL_OFFSETOF(ParticlesGeom, restitution_coef)},
    { /* sentinel to mark end of list */ }
  };

  OWLGeomType ParticlesGeomType
    = owlGeomTypeCreate(context,
                        OWL_GEOMETRY_USER,
                        sizeof(ParticlesGeom),
                        ParticlesGeomVars,-1);
  owlGeomTypeSetBoundsProg(ParticlesGeomType,
                           module,"Particles");
  owlGeomTypeSetIntersectProg(ParticlesGeomType,0,
                              module,"Particles_cd");

  owlBuildPrograms(context);
  
  // ------------------------------------------------------------------
  // create actual geometry
  // ------------------------------------------------------------------

  OWLGeom ParticlesGeom
    = owlGeomCreate(context, ParticlesGeomType);
  owlGeomSetPrimCount(ParticlesGeom, NUM_PARTICLES);

  OWLBuffer particlesBuffer
    = owlDeviceBufferCreate(context,OWL_USER_TYPE(h_particles[0]),
                            NUM_PARTICLES,h_particles.data());
  owlGeomSetBuffer(ParticlesGeom, "particles", particlesBuffer);

  owlGeomSet1f(ParticlesGeom, "stiffness", stiffness);		
  owlGeomSet1f(ParticlesGeom, "restitution_coef", restitution_coef);		
  
  //allocating rest of the needed buffers 
#if RENDER==1
  //buffers for raygen_img
  OWLBuffer img_buffer
    = owlHostPinnedBufferCreate(context,OWL_INT,fbSize.x*fbSize.y);
#endif

  //buffers for global params
  OWLBuffer new_accelerationsBuffer //should be init to current acceleration
    = owlDeviceBufferCreate(context,OWL_FLOAT3,NUM_PARTICLES, accelerations.data());
 
  OWLBuffer old_accelerationsBuffer //should be init to current acceleration
    = owlDeviceBufferCreate(context,OWL_FLOAT3,NUM_PARTICLES, accelerations.data());  
  
#if COUNT_COLLISIONS==1
  OWLBuffer col_countBuffer
    = owlHostPinnedBufferCreate(context,OWL_INT, NUM_PARTICLES);   
  OWLBuffer aabb_countBuffer
    = owlHostPinnedBufferCreate(context,OWL_INT, NUM_PARTICLES);   
#endif 
  
  // ------------------------------------------------------------------
  // set up all accel(s) we need to trace into those groups
  // ------------------------------------------------------------------

  OWLGeom  userGeoms[] = {
    ParticlesGeom
  };

	auto start_b = std::chrono::steady_clock::now();
  OWLGroup particlesGroup
    // = owlUserGeomGroupCreate(context,1,userGeoms);
    = owlUserGeomGroupCreate(context,1,userGeoms,OPTIX_BUILD_FLAG_ALLOW_UPDATE);
  owlGroupBuildAccel(particlesGroup);

  OWLGroup world
    // = owlInstanceGroupCreate(context,1,&particlesGroup);
    = owlInstanceGroupCreate(context,1,&particlesGroup,
                              nullptr, nullptr,OWL_MATRIX_FORMAT_OWL,
                              OPTIX_BUILD_FLAG_ALLOW_UPDATE);
  owlGroupBuildAccel(world);

  auto end_b = std::chrono::steady_clock::now();
	auto build_time = std::chrono::duration_cast<std::chrono::microseconds>(end_b - start_b);
	
  OWLVarDecl myGlobalsVars[] = {
  {"new_accelerations", OWL_BUFPTR, OWL_OFFSETOF(MyGlobals, new_accelerations)},
#if COUNT_COLLISIONS==1
  {"col_count", OWL_BUFPTR, OWL_OFFSETOF(MyGlobals, col_count)},
  {"aabb_count", OWL_BUFPTR, OWL_OFFSETOF(MyGlobals, aabb_count)},
#endif
  { /* sentinel to mark end of list */ }
	};

	OWLParams lp = owlParamsCreate(context,sizeof(MyGlobals),myGlobalsVars,-1);
  owlParamsSetBuffer(lp,"new_accelerations",new_accelerationsBuffer);	
#if COUNT_COLLISIONS==1
  owlParamsSetBuffer(lp,"col_count",col_countBuffer);
  owlParamsSetBuffer(lp,"aabb_count",aabb_countBuffer);
#endif

#if RENDER==1
  // set up miss prog
  OWLVarDecl missProgVars[] = {
    { /* sentinel to mark end of list */ }
  };
  // ........... create object  ............................
  OWLMissProg missProg
    = owlMissProgCreate(context,module,"miss",sizeof(MissProgData),
                        missProgVars,-1);
  owlMissProgSet(context,0,missProg);

  //set up ray gen program
	OWLVarDecl rayGenVars[] = {
    { "img_buffer",    OWL_BUFPTR, OWL_OFFSETOF(RayGenData_img,img_buffer)},
    { "fbSize",        OWL_INT2,   OWL_OFFSETOF(RayGenData_img,fbSize)},
    { "world",         OWL_GROUP,  OWL_OFFSETOF(RayGenData_img,world)},
    { "camera.org",    OWL_FLOAT3, OWL_OFFSETOF(RayGenData_img,camera.origin)},
    { "camera.llc",    OWL_FLOAT3, OWL_OFFSETOF(RayGenData_img,camera.lower_left_corner)},
    { "camera.horiz",  OWL_FLOAT3, OWL_OFFSETOF(RayGenData_img,camera.horizontal)},
    { "camera.vert",   OWL_FLOAT3, OWL_OFFSETOF(RayGenData_img,camera.vertical)},
    { /* sentinel to mark end of list */ }
  };

	// ........... create object  ............................
	OWLRayGen rayGen_img
		= owlRayGenCreate(context,module,"rayGen_img",
			                sizeof(RayGenData_img),
			                rayGenVars,-1);
                      
  // ----------- compute variable values  ------------------
  const float vfov = fovy;
  const vec3f vup = lookUp;
  const float aspect = fbSize.x / float(fbSize.y);
  const float theta = vfov * ((float)M_PI) / 180.0f;//20*(pi/180)
  const float half_height = tanf(theta / 2.0f);
  const float half_width = aspect * half_height;
  const float focusDist = 10.f;
  const vec3f origin = lookFrom;
  const vec3f w = normalize(lookFrom - lookAt);
  const vec3f u = normalize(cross(vup, w));
  const vec3f v = cross(w, u);
  const vec3f lower_left_corner
    = origin - half_width * focusDist*u - half_height * focusDist*v - focusDist * w;
  const vec3f horizontal = 2.0f*half_width*focusDist*u;
  const vec3f vertical = 2.0f*half_height*focusDist*v;

  // ----------- set variables  ----------------------------
  owlRayGenSetBuffer(rayGen_img,"img_buffer",   img_buffer);
  owlRayGenSet2i    (rayGen_img,"fbSize",       (const owl2i&)fbSize);
  owlRayGenSetGroup (rayGen_img,"world",        world);
  owlRayGenSet3f    (rayGen_img,"camera.org",   (const owl3f&)origin);
  owlRayGenSet3f    (rayGen_img,"camera.llc",   (const owl3f&)lower_left_corner);
  owlRayGenSet3f    (rayGen_img,"camera.horiz", (const owl3f&)horizontal);
  owlRayGenSet3f    (rayGen_img,"camera.vert",  (const owl3f&)vertical);
#endif  

  //raygen vars for cd
  OWLVarDecl rayGenVars_cd[] = {
    { "particles", OWL_BUFPTR, OWL_OFFSETOF(RayGenData_cd,particles)},
    { "world",         OWL_GROUP,  OWL_OFFSETOF(RayGenData_cd,world)},	
    { /* sentinel to mark end of list */ }
  };

  OWLRayGen rayGen_cd
    = owlRayGenCreate(context,module,"rayGen_cd",
                      sizeof(RayGenData_cd),
                      rayGenVars_cd,-1);
  
  owlRayGenSetBuffer(rayGen_cd,"particles",particlesBuffer);
  owlRayGenSetGroup (rayGen_cd,"world",        world);        

  owlBuildPrograms(context);
  owlBuildPipeline(context);
  owlBuildSBT(context);


  //matching up some iterations with Taichi cache warmup
  for(int i_temp=0; i_temp<200/4; i_temp++)
  {    
    for(int j=0; j<3; j++)
    {
      vec3f *new_as = (vec3f*)owlBufferGetPointer(new_accelerationsBuffer,0);
      vec3f *old_as = (vec3f*)owlBufferGetPointer(old_accelerationsBuffer,0);
      Particle *new_p = (Particle*)owlBufferGetPointer(particlesBuffer,0);      
      dim3 grid((NUM_PARTICLES+1023)/1024, 1, 1);
      dim3 block(1024, 1, 1);
      update<<<grid, block>>>(dt, 0.f, new_as, old_as, new_p);
      cudaDeviceSynchronize();
      
      // refitting bvh
      owlGroupRefitAccel(particlesGroup);
      owlGroupRefitAccel(world);
             
      owlLaunch2D(rayGen_cd,fbSize_cd.x,fbSize_cd.y,lp);
    }

    vec3f *new_as2 = (vec3f*)owlBufferGetPointer(new_accelerationsBuffer,0);
    vec3f *old_as2 = (vec3f*)owlBufferGetPointer(old_accelerationsBuffer,0);
    Particle *new_p2 = (Particle*)owlBufferGetPointer(particlesBuffer,0);      
    dim3 grid2((NUM_PARTICLES+1023)/1024, 1, 1);
    dim3 block2(1024, 1, 1);
    update<<<grid2, block2>>>(dt, 0.f, new_as2, old_as2, new_p2);
    cudaDeviceSynchronize();
    
    // refitting bvh
    owlGroupBuildAccel(particlesGroup);
    owlGroupBuildAccel(world);
    owlBuildSBT(context); 
    
    owlLaunch2D(rayGen_cd,fbSize_cd.x,fbSize_cd.y,lp);
  }

  cout<<"warm up complete\n";

  auto start = std::chrono::steady_clock::now();
  auto end = std::chrono::steady_clock::now();
  auto cd_time = std::chrono::duration_cast<std::chrono::microseconds>(end - end);
  auto update_time = cd_time;
  // auto img_time = cd_time;
  int curr_iteration = 0;

  auto start1 = std::chrono::steady_clock::now();

  for(int frame=0; frame<num_frames; frame++)
  {
    #if COUNT_COLLISIONS==1
      long temp_collisions = 0;
      long temp_aabb_coll = 0;
    #endif
    ///////////////collision detection
    for(int sub_step=0; sub_step<iterations_per_frame/4; sub_step++)
    { 
      for(int j=0; j<3; j++)
      {
        // //updating collision response
        start = std::chrono::steady_clock::now();
        curr_iteration++;
        float angle = (curr_iteration * angular_speed) /inv_dt;
        vec3f *new_as = (vec3f*)owlBufferGetPointer(new_accelerationsBuffer,0);
        vec3f *old_as = (vec3f*)owlBufferGetPointer(old_accelerationsBuffer,0);
        Particle *new_p = (Particle*)owlBufferGetPointer(particlesBuffer,0);      
        dim3 grid((NUM_PARTICLES+1023)/1024, 1, 1);
        dim3 block(1024, 1, 1);
        update<<<grid, block>>>(dt, angle, new_as, old_as, new_p);
        cudaDeviceSynchronize();
        end = std::chrono::steady_clock::now();
        auto temp2 = std::chrono::duration_cast<std::chrono::microseconds>(end - start); 
        update_time += temp2;
        
        // refitting bvh
        start = std::chrono::steady_clock::now();
        owlGroupRefitAccel(particlesGroup);
        owlGroupRefitAccel(world);
        // owlGroupBuildAccel(particlesGroup);
        // owlGroupBuildAccel(world);
        // owlBuildSBT(context);
        end = std::chrono::steady_clock::now();
        auto temp3 = std::chrono::duration_cast<std::chrono::microseconds>(end - start); 
        build_time += temp3;

        //launch raygen kernel for collision handling
        start = std::chrono::steady_clock::now();
        owlLaunch2D(rayGen_cd,fbSize_cd.x,fbSize_cd.y,lp);
        end = std::chrono::steady_clock::now();
        auto temp1 = std::chrono::duration_cast<std::chrono::microseconds>(end - start); 
        cd_time += temp1;
      }

      start = std::chrono::steady_clock::now();
      curr_iteration++;
      float angle2 = (curr_iteration * angular_speed) /inv_dt;
      vec3f *new_as2 = (vec3f*)owlBufferGetPointer(new_accelerationsBuffer,0);
      vec3f *old_as2 = (vec3f*)owlBufferGetPointer(old_accelerationsBuffer,0);
      Particle *new_p2 = (Particle*)owlBufferGetPointer(particlesBuffer,0);      
      dim3 grid2((NUM_PARTICLES+1023)/1024, 1, 1);
      dim3 block2(1024, 1, 1);
      update<<<grid2, block2>>>(dt, angle2, new_as2, old_as2, new_p2);
      cudaDeviceSynchronize();
      end = std::chrono::steady_clock::now();
      auto temp2 = std::chrono::duration_cast<std::chrono::microseconds>(end - start); 
      update_time += temp2;
      
      // refitting bvh
      start = std::chrono::steady_clock::now();
      owlGroupBuildAccel(particlesGroup);
      owlGroupBuildAccel(world);
      owlBuildSBT(context); 
      end = std::chrono::steady_clock::now();
      auto temp3 = std::chrono::duration_cast<std::chrono::microseconds>(end - start); 
      build_time += temp3;

      //launch raygen kernel for collision handling
      start = std::chrono::steady_clock::now();
      owlLaunch2D(rayGen_cd,fbSize_cd.x,fbSize_cd.y,lp);
      end = std::chrono::steady_clock::now();
      auto temp1 = std::chrono::duration_cast<std::chrono::microseconds>(end - start); 
      cd_time += temp1;

      #if COUNT_COLLISIONS==1
        int *counts = (int*)owlBufferGetPointer(col_countBuffer,0);
        temp_collisions = 0;
        for(int c_i=0; c_i<NUM_PARTICLES; c_i++){
          temp_collisions += counts[c_i];
          // if(counts[c_i])
          //   printf("%d %d\n", sub_step, c_i);
        }
        // collisions_substep.push_back(temp_collisions);
        // collisions += temp_collisions;
        // std::cout << temp_collisions << std::endl;
        owlBufferClear(col_countBuffer);

        int *aabb_counts = (int*)owlBufferGetPointer(aabb_countBuffer,0);
        temp_aabb_coll = 0;
        for(int c_i=0; c_i<NUM_PARTICLES; c_i++){
          temp_aabb_coll += aabb_counts[c_i];
        }
        owlBufferClear(aabb_countBuffer);
      #endif
    }

    #if COUNT_COLLISIONS==1
      std::cout << temp_collisions << std::endl;
      std::cout << temp_aabb_coll << std::endl;
    #endif


    #if RENDER==1
    //producing image after particle positions are updated
      start = std::chrono::steady_clock::now();
      owlGeomTypeSetClosestHit(ParticlesGeomType,0,
                              module,"Particles_img");
      owlGeomTypeSetIntersectProg(ParticlesGeomType,0,
                                  module,"Particles_img");

      owlBufferClear(img_buffer);  
      owlBuildPrograms(context);
      owlBuildPipeline(context);
      owlBuildSBT(context);

      //launch raygen kernel for rendering the scene
      owlLaunch2D(rayGen_img,fbSize.x,fbSize.y, lp);

      //render the scene as image
      char outFileName_char[100];
      sprintf(outFileName_char, "output/frame_%04d.png", frame);

      uint32_t *fb = (uint32_t*)owlBufferGetPointer(img_buffer,0);
      assert(fb);
      stbi_write_png(outFileName_char, fbSize.x,fbSize.y,4,
                    fb,fbSize.x*sizeof(uint32_t));

      owlGeomTypeSetIntersectProg(ParticlesGeomType,0,
                      module,"Particles_cd");
      owlBuildPrograms(context);
      owlBuildPipeline(context);  
      owlBuildSBT(context);

      end = std::chrono::steady_clock::now();
      // img_time += std::chrono::duration_cast<std::chrono::microseconds>(end - start);
      
    #endif
  }

  // end = std::chrono::steady_clock::now();
  // auto total_time = std::chrono::duration_cast<std::chrono::microseconds>(end - start1);
  // cout<<"total time: "<<total_time.count()/1000.0<<endl;

  
  cout<<NUM_PARTICLES<<endl;
  cout<<num_frames<<endl;
  cout<<GRAVITY<<endl;
  cout<<resti_coef<<endl;
  cout<<BOUNCE_COEF<<endl;
  cout<<angular_speed<<endl;
  std::cout << fixed << build_time.count()/1000.0 << std::endl;
  std::cout << fixed << cd_time.count()/1000.0 << std::endl;
  std::cout << fixed << update_time.count()/1000.0 << std::endl;
  std::cout << fixed << build_time.count()/1000.0
                +cd_time.count()/1000.0
                +update_time.count()/1000.0 << std::endl;
   
  // ofstream outfile;
  // outfile.open ("log_5m_rebuild.txt");
  // myfile << <<NUM_PARTICLES<<endl;
  // myfile <<num_frames<<endl;
  // myfile << build_time.count()/1000.0 << std::endl;
  // myfile << cd_time.count()/1000.0 << std::endl;
  // myfile << update_time.count()/1000.0 << std::endl;
  // myfile << build_time.count()/1000.0
  //               +cd_time.count()/1000.0
  //               +update_time.count()/1000.0 << std::endl;
  // myfile.close();


  // owlBufferDestroy(old_accelerationsBuffer);
  owlContextDestroy(context);

}