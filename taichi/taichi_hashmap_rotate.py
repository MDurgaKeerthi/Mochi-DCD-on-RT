# This code is adopted from the following sources:
# https://github.com/Denver-Pilphis/taichi_dem/tree/submit/Denver-Pilphis_MuGdxy
# https://github.com/taichi-dev/taichi_dem

import random
import taichi as ti
import taichi.math as tm
import numpy as np
import sys
import timeit
import time

# Init taichi context
# Device memory size is recommended to be 75% of your GPU VRAM
ti.init(arch=ti.gpu, debug=False)

#=====================================
# Type Definition
#=====================================
Real = ti.f32
Integer = ti.i32
Vector3 = ti.types.vector(3, Real)
Vector3i = ti.types.vector(3, Integer)


#=====================================
# DEM Simulation Configuration
#=====================================
# set_domain_min: Vector3 = Vector3(-200.0, -200.0, -30.0)
# set_domain_max: Vector3 = Vector3(200.0, 200.0, 90.0)
set_domain_min: Vector3 = Vector3(.0, .0, .0)
set_domain_max: Vector3 = Vector3(16.0, 16.0, 1.0)

# reserve collision pair count as (set_collision_pair_init_capacity_factor * n)
set_collision_pair_init_capacity_factor = 256 #increase for 4m

#=====================================
# Environmental Variables
#=====================================
DoublePrecisionTolerance: float = 1e-12; # Boundary between zeros and non-zeros
MaxParticleCount: int = 1000000000;

num_grains = int(sys.argv[1]) # Number of grains

stiffness = 8e3
restitution_coef = 0.5
bounce_coef = 0.1  # Velocity damping
gravity = -9.81
dt = 0.00005  # Larger dt might lead to unstable results.
inv_dt = 20000 #1/dt
iterations_per_frame = 800 #number of iterations per frame = 1/(dt*frame_rate)
num_frames = int(sys.argv[2]) #total number of images to generate
box_length = float(sys.argv[4])
angular_speed = 3.14*0.25 #radians per sec


set_domain_min: Vector3 = Vector3(.0, .0, .0)
set_domain_max: Vector3 = Vector3(box_length, box_length, box_length)

#=====================================
# Utils
#=====================================

def next_pow2(x):
    x -= 1
    x |= (x >> 1)
    x |= (x >> 2)
    x |= (x >> 4)
    x |= (x >> 8)
    x |= (x >> 16)
    return x + 1

def round32(n:ti.i32):
    if(n % 32 == 0): return n
    else: return ((n >> 5) + 1) << 5

@ti.func
def round32d(n:ti.i32):
    if(n % 32 == 0): return n
    else: return ((n >> 5) + 1) << 5

@ti.kernel
def init_points_col(points: ti.template()):
    for i in range(points.shape[0]):
        points[i] = [1 / num_grains, 0.5, 1 / num_grains]


#======================================
# Broad Phase Collision Detection
#======================================
@ti.data_oriented
class PrefixSumExecutor:
    def __init__(self):
        self.tree:ti.SNode = None
        self.temp:ti.StructField = None

    def _resize_temp(self, n):
        ti.sync()
        if(self.tree != None):
            if(self.temp.shape[0] >= n): return
            else: pass
                # self.tree.destroy()
        # ti.sync()
        # realloc
        #print(f"resize_prefix_sum_temp:{n}")
        fb = ti.FieldsBuilder()
        self.temp = ti.field(Integer)
        fb.dense(ti.i, n).place(self.temp)
        self.tree = fb.finalize()
    
    @ti.kernel
    def serial(self, output:ti.template(), input:ti.template()):
        n = input.shape[0]
        output[0] = 0
        ti.loop_config(serialize=True)
        for i in range(1, n): 
            output[i] = output[i - 1] + input[i - 1]

    @ti.kernel
    def _down(self, d:Integer, 
                    n:Integer,
                    offset:ti.template(),
                    output:ti.template()):
            for i in range(n):
                if(i < d):
                    ai = offset*(2*i+1)-1
                    bi = offset*(2*i+2)-1
                    output[bi] += output[ai]
    
    @ti.kernel
    def _up(self,
            d:Integer, 
            n:Integer,
            offset:ti.template(),
            output:ti.template()):
        for i in range(n):
            if(i < d):
                ai = offset*(2*i+1)-1
                bi = offset*(2*i+2)-1
                tmp = output[ai]
                output[ai] = output[bi]
                output[bi] += tmp
    
    @ti.kernel
    def _copy(self, n:Integer,
              output:ti.template(),
              input:ti.template()):
        for i in range(n): output[i] = input[i]
    @ti.kernel
    def _copy_and_clear(self, n:Integer, npad:Integer, temp:ti.template(), input:ti.template()):
        for i in range(n): temp[i] = input[i]
        for i in range(n, npad): temp[i] = 0

    def parallel_fast(self, output, input, cal_total = False):
        ti.static_assert(next_pow2(input.shape[0])==input.shape[0], "parallel_fast requires input count = 2**p")
        n:ti.i32 = input.shape[0]
        d = n >> 1
        self._copy(n, output,input)
        offset = 1
        while(d > 0):
            self._down(d,n,offset,output)
            offset <<= 1
            d >>= 1
        
        output[n-1] = 0
        d = 1
        while(d < n):
            offset >>= 1
            self._up(d,n,offset,output)
            d <<= 1
        if(cal_total): return output[n-1] + input[n -1]
    
    def parallel(self,output,input,cal_total = False):
        n:ti.i32 = input.shape[0]
        npad = next_pow2(n)
        self._resize_temp(npad)
        self._copy_and_clear(n,npad,self.temp,input)
        d = npad >> 1
        offset = 1
        while(d > 0):
            self._down(d,npad,offset,self.temp)
            offset <<= 1
            d >>= 1
        
        self.temp[npad-1] = 0
        d = 1
        while(d < npad):
            offset >>= 1
            self._up(d,npad,offset,self.temp)
            d <<= 1
        self._copy(n, output, self.temp)
        if(cal_total): return output[n-1] + input[n -1]


@ti.data_oriented
class BPCD:
    '''
    Broad Phase Collision Detection
    '''
    IGNORE_USER_DATA = -1
    ExplicitCollisionPair = 1
    Implicit = 0
    @ti.dataclass
    class HashCell:
        offset : Integer
        count : Integer
        current : Integer
    
    # class Statistics:
    #     def __init__(self):
    #         self.MaxCountInACell = 0
    #         self.ActiveCell = 0
    #     def clear(self):
    #         self.MaxCountInACell = 0
    #         self.ActiveCell = 0

    def __init__(self, particle_count:Integer,hash_table_size:Integer, max_radius:Real, domain_min:Vector3, type):
        self.type = type
        self.cell_size = max_radius * 4
        self.domain_min = domain_min
        self.hash_table = BPCD.HashCell.field(shape=hash_table_size)
        self.particle_id = ti.field(Integer, particle_count)
        # collision pair list
        self.cp_list:ti.StructField
        # collision pair range
        self.cp_range:ti.StructField 
        # manage cp_list
        self.cp_tree_node:ti.SNode = None
        self.pse = PrefixSumExecutor()
        if(type == BPCD.ExplicitCollisionPair):
            self._resize_cp_list(set_collision_pair_init_capacity_factor * particle_count)
            self.cp_range = Range.field(shape=particle_count)
        self.index_time = 0.0
        self.find_collision_time = 0.0
        
    def create(particle_count:Integer, max_radius:Real, domain_min:Vector3, domain_max:Vector3, type = Implicit):
        v = (domain_max - domain_min) / (4 * max_radius)
        size : ti.i32 = int(v[0] * v[1] * v[2])
        size = next_pow2(size)
        size = max(size, 1 << 20)
        size = min(size, 1 << 22)
        return BPCD(particle_count,size,max_radius,domain_min, type)

    def detect_collision(self, 
                          positions):
        '''
        positions: field of Vector3
        bounding_sphere_radius: field of Real
        '''
        t_0 = timeit.default_timer()
        self._setup_collision(positions) 
        self.pse.parallel_fast(self.hash_table.offset, self.hash_table.count)
        self._put_particles(positions)
        ti.sync()
        t_1 = timeit.default_timer()
        self.index_time += round((t_1 - t_0) * 10 ** 3, 3)

        # if(self.type == BPCD.Implicit or collision_resolve_callback != None):
        #     self._solve_collision(positions, collision_resolve_callback)
        # elif(self.type == BPCD.ExplicitCollisionPair):
        t_0 = timeit.default_timer()
        self._clear_collision_pair()
        self._search_hashtable0(positions, self.cp_list)
        total = self.pse.parallel(self.cp_range.offset, self.cp_range.count, cal_total = True)
        if(total > self.cp_list.shape[0]):
            count = max(total, self.cp_list.shape[0] + positions.shape[0] * set_collision_pair_init_capacity_factor)
            self._resize_cp_list(count)
        self._search_hashtable1(positions, self.cp_list)
        ti.sync()
        t_1 = timeit.default_timer()
        self.find_collision_time += round((t_1 - t_0) * 10 ** 3, 3)

    def get_collision_pair_list(self):
        return self.cp_list
    
    def get_collision_pair_range(self):
        return self.cp_range
    
    def _resize_cp_list(self, n):
        #print(f"resize_cp_list:{n}")
        ti.sync()
        # if(self.cp_tree_node!=None):
        #     self.cp_tree_node.destroy()
        fb = ti.FieldsBuilder()
        self.cp_list = ti.field(Integer)
        fb.dense(ti.i, n).place(self.cp_list)
        self.cp_tree_node = fb.finalize()  # Finalizes the FieldsBuilder and returns a SNodeTree
        
    @ti.func
    def _count_particles(self, position:Vector3):
        ht = ti.static(self.hash_table)
        count = ti.atomic_add(ht[self.hash_codef(position)].count, 1)
    
    @ti.kernel
    def _put_particles(self, positions:ti.template()):
        ht = ti.static(self.hash_table)
        pid = ti.static(self.particle_id)
        for i in positions:
            hash_cell = self.hash_codef(positions[i])
            loc = ti.atomic_add(ht[hash_cell].current, 1)
            offset = ht[hash_cell].offset
            pid[offset + loc] = i

    @ti.func
    def _clear_hash_cell(self, i:Integer):
        ht = ti.static(self.hash_table)
        ht[i].offset = 0
        ht[i].current = 0
        ht[i].count = 0

    @ti.kernel
    def _search_hashtable0(self,positions:ti.template(), cp_list:ti.template()):
        cp_range = ti.static(self.cp_range)
        ht = ti.static(self.hash_table)
        for i in positions:
            o = positions[i]
            ijk = self.cell(o)
            xyz = self.cell_center(ijk)
            Zero = Vector3i(0,0,0)
            dxyz = Zero

            for k in ti.static(range(3)):
                d = o[k] - xyz[k]
                if(d > 0): dxyz[k] = 1
                else: dxyz[k] = -1

            cells = [ ijk,
                      ijk + Vector3i(dxyz[0],   0      ,    0), 
                      ijk + Vector3i(0,         dxyz[1],    0), 
                      ijk + Vector3i(0,         0,          dxyz[2]),
                      
                      ijk + Vector3i(0,         dxyz[1],    dxyz[2]), 
                      ijk + Vector3i(dxyz[0],   0,          dxyz[2]), 
                      ijk + Vector3i(dxyz[0],   dxyz[1],    0), 
                      ijk + dxyz 
                    ]
            
            for k in ti.static(range(len(cells))):
                hash_cell = ht[self.hash_code(cells[k])]
                if(hash_cell.count > 0):
                    for idx in range(hash_cell.offset, hash_cell.offset + hash_cell.count):
                        pid = self.particle_id[idx]
                        if(pid > i): 
                            ti.atomic_add(cp_range[i].count, 1)
    
    @ti.kernel
    def _search_hashtable1(self,positions:ti.template(), cp_list:ti.template()):
        cp_range = ti.static(self.cp_range)
        ht = ti.static(self.hash_table)
        for i in positions:
            o = positions[i]
            ijk = self.cell(o)
            xyz = self.cell_center(ijk)
            Zero = Vector3i(0,0,0)
            dxyz = Zero

            for k in ti.static(range(3)):
                d = o[k] - xyz[k]
                if(d > 0): dxyz[k] = 1
                else: dxyz[k] = -1

            cells = [ ijk,
                      ijk + Vector3i(dxyz[0],   0      ,    0), 
                      ijk + Vector3i(0,         dxyz[1],    0), 
                      ijk + Vector3i(0,         0,          dxyz[2]),
                      
                      ijk + Vector3i(0,         dxyz[1],    dxyz[2]), 
                      ijk + Vector3i(dxyz[0],   0,          dxyz[2]), 
                      ijk + Vector3i(dxyz[0],   dxyz[1],    0), 
                      ijk + dxyz 
                    ]
            
            for k in ti.static(range(len(cells))):
                hash_cell = ht[self.hash_code(cells[k])]
                if(hash_cell.count > 0):
                    for idx in range(hash_cell.offset, hash_cell.offset + hash_cell.count):
                        pid = self.particle_id[idx]
                        if(pid > i): 
                            current = ti.atomic_add(cp_range[i].current, 1)
                            cp_list[cp_range[i].offset + current] = pid

    @ti.kernel
    def _clear_collision_pair(self):
        for i in self.cp_range:
            self.cp_range[i].offset = 0
            self.cp_range[i].count = 0
            self.cp_range[i].current = 0
    
    
    @ti.kernel
    def _setup_collision(self, positions:ti.template()):
        ht = ti.static(self.hash_table)
        for i in ht: 
            self._clear_hash_cell(i)
        for i in positions: 
            self._count_particles(positions[i])
    
    # https://stackoverflow.com/questions/1024754/how-to-compute-a-3d-morton-number-interleave-the-bits-of-3-ints
    @ti.func
    def morton3d32(x:Integer,y:Integer,z:Integer) -> Integer:
        answer = 0
        x &= 0x3ff
        x = (x | x << 16) & 0x30000ff
        x = (x | x << 8) & 0x300f00f
        x = (x | x << 4) & 0x30c30c3
        x = (x | x << 2) & 0x9249249
        y &= 0x3ff
        y = (y | y << 16) & 0x30000ff
        y = (y | y << 8) & 0x300f00f
        y = (y | y << 4) & 0x30c30c3
        y = (y | y << 2) & 0x9249249
        z &= 0x3ff
        z = (z | z << 16) & 0x30000ff
        z = (z | z << 8) & 0x300f00f
        z = (z | z << 4) & 0x30c30c3
        z = (z | z << 2) & 0x9249249
        answer |= x | y << 1 | z << 2
        return answer
    
    @ti.func
    def hash_codef(self, xyz:Vector3): 
        return self.hash_code(self.cell(xyz))
    
    @ti.func
    def hash_code(self, ijk:Vector3i): 
        return BPCD.morton3d32(ijk[0],ijk[1],ijk[2]) % self.hash_table.shape[0]

    @ti.func
    def cell(self, xyz:Vector3):
        ijk = ti.floor((xyz - self.domain_min) / self.cell_size, Integer)
        return ijk

    @ti.func
    def coord(self, ijk:Vector3i):
        return ijk * self.cell_size + self.domain_min

    @ti.func
    def cell_center(self, ijk:Vector3i):
        ret = Vector3(0,0,0)
        for i in ti.static(range(3)):
            ret[i] = (ijk[i] + 0.5) * self.cell_size + self.domain_min[i]
        return ret


#======================================
# Data Class Definition
#======================================

# Particle in DEM
# Denver Pilphis: keep spherical shape at this stage, added particle attributes to make the particle kinematically complete
@ti.dataclass
class Grain: # Size: 296B
    ID: Integer # Record Grain ID
    radius: ti.f32  # Radius, double
    mass : ti.f32
    position: Vector3  # Position, Vector3
    velocity: Vector3  # Velocity, Vector3
    acceleration: Vector3  # Acceleration, Vector3
    force: Vector3  # Force, Vector3

# Contact in DEM
# In this example, the Edinburgh Bond Particle Model (EBPM), along with Hertz-Mindlin model, is implemented
# Reference: Brown et al. (2014) A bond model for DEM simulation of cementitious materials and deformable structures.
# https://doi.org/10.1007/s10035-014-0494-4
# Reference: Mindlin and Deresiewicz (1953) Elastic spheres in contact under varying oblique forces.
# https://doi.org/10.1115/1.4010702
@ti.dataclass
class Contact: # Size: 144B
    i:Integer
    j:Integer
    # Contact status
    isActive : Integer # Contact exists: 1 - exist 0 - not exist
    isBonded : Integer # Contact is bonded: 1 - bonded, use EBPM 0 - unbonded, use Hertz-Mindlin
    # Common Parameters
    materialType_i: Integer
    materialType_j: Integer
    # rotationMatrix : DEMMatrix # Rotation matrix from global to local system of the contact
    position : Vector3 # Position of contact point in GLOBAL coordinate
    # radius : Real # Section radius: r = rratio * min(r1, r2), temporarily calculated in evaluation
    # length : Real # Length of the bond
    # EBPM parts
    force_a : Vector3 # Contact force at side a in LOCAL coordinate
    moment_a : Vector3 # Contact moment/torque at side a in LOCAL coordinate
    # force_b = - force_a due to equilibrium
    # force_b : Vector3 # Contact force at side b in LOCAL coordinate
    moment_b : Vector3 # Contact moment/torque at side b in LOCAL coordinate
    # Hertz-Mindlin parts
    shear_displacement: Vector3 # Shear displacement stored in the contact


@ti.dataclass
class Range:
    offset:Integer
    count:Integer
    current:Integer


@ti.dataclass
class IOContact: # Size: 64B
    '''
    Contact data for IO
    '''
    i:Integer
    j:Integer
    position:Vector3
    force_a:Vector3
    isBonded:Integer
    isActive:Integer



@ti.data_oriented
class DEMSolver:
    def __init__(self):
        # Broad phase collisoin detection
        self.bpcd:BPCD

        self.grain_field:ti.StructField
        self.cp:ti.StructField # collision pairs
        self.cn:ti.SNode # collision pair node

        self.resolve_time:ti.f32
        self.update_time:ti.f32

    def init_particle_fields(self, file_name:str, domain_min:Vector3, domain_max:Vector3):
        fp = open(file_name, encoding="UTF-8")        
        self.grain_field = Grain.field(shape=(num_grains))

        # fp.readline()
        # fp.readline()
        # fp.readline()
        # for i in range(num_grains):
        #     line = fp.readline()
        #     if (line==''): break
        #     tokens:list[str] = line.split(' ')
            
        #     self.grain_field[i].ID = int(tokens[0])
        #     volume = float(tokens[2])
        #     self.grain_field[i].radius = tm.pow(volume * 3.0 / 4.0 / tm.pi, 1.0 / 3.0)
        #     self.grain_field[i].mass = float(tokens[3])
        #     self.grain_field[i].position = Vector3(float(tokens[4]), float(tokens[5]), float(tokens[6]))
        #     self.grain_field[i].velocity = Vector3(float(tokens[7]), float(tokens[8]), float(tokens[9]))
        #     self.grain_field[i].force = Vector3(0,0,0)

        for i in range(num_grains):
            line = fp.readline()
            if (line==''): break
            tokens:list[str] = line.split(' ')
            
            self.grain_field[i].ID = i
            self.grain_field[i].position = Vector3(float(tokens[0]), float(tokens[1]), float(tokens[2]))
            self.grain_field[i].radius = float(tokens[3])
            self.grain_field[i].mass = float(tokens[4])
            self.grain_field[i].velocity = Vector3(0,0,0)
            self.grain_field[i].force = Vector3(0,gravity * self.grain_field[i].mass,0)
        
        np_rad = self.grain_field.radius.to_numpy()        
        max_radius = np.max(np_rad)
        # r = cal_neighbor_search_radius(max_radius)
        self.bpcd = BPCD.create(num_grains, max_radius, domain_min, domain_max, BPCD.ExplicitCollisionPair)
        
        self.resolve_time = 0.0
        self.update_time = 0.0
        # self.cf = Contact.field(shape=set_max_coordinate_number * num_grains)
        # self.cfn = ti.field(Integer, shape=num_grains)


# # >>> contact field utils
#     @ti.func
#     def append_contact_offset(self, i):
#         ret = -1
#         offset = ti.atomic_add(self.cfn[i], 1)
#         if(offset < set_max_coordinate_number):
#             ret =  i * set_max_coordinate_number + offset
#         return ret

#     @ti.func
#     def search_active_contact_offset(self, i, j):
#         ret = -1
#         for offset in range(self.cfn[i]):
#             if (self.cf[i * set_max_coordinate_number + offset].j == j 
#                 and self.cf[i * set_max_coordinate_number + offset].isActive):
#                     ret = i * set_max_coordinate_number + offset
#                     break
#         return ret
    
#     @ti.func 
#     def remove_inactive_contact(self, i):
#         active_count = 0
#         for j in range(self.cfn[i]):
#             if(self.cf[i * set_max_coordinate_number + j].isActive): active_count+=1
#         offset = 0
#         for j in range(self.cfn[i]):
#             if(self.cf[i * set_max_coordinate_number + j].isActive):
#                 self.cf[i * set_max_coordinate_number + offset] = self.cf[i * set_max_coordinate_number + j]
#                 offset += 1
#                 if(offset >= active_count): break
#         for j in range(active_count, self.cfn[i]):
#             self.cf[i * set_max_coordinate_number + j].isActive = False
#         self.cfn[i] = active_count
# # <<< contact field utils


# >>> collision bit table utils
    @ti.kernel
    def clear_cp_bit_table(self):
        ti.loop_config(bit_vectorize=True)
        for i in ti.grouped(self.cp):
            self.cp[i] = 0

    @ti.func
    def set_collision_bit_callback(self, i:ti.i32, j:ti.i32, cp:ti.template(), n:ti.template()):
        idx = i * n + j
        cp[idx] = 1


    # @ti.func
    # def get_collision_bit(self, i:ti.i32, j:ti.i32):
    #     n = self.gf.shape[0]
    #     idx = i * n + j
    #     return self.cp[idx]


    # @ti.kernel
    # def cp_bit_table_resolve_collision(self):
    #     size = self.gf.shape[0]
    #     for i,j in ti.ndrange(size, size):
    #         if(self.get_collision_bit(i,j)): self.resolve(i, j)
# <<< collision bit table utils


# >>> collision pair list utils
    @ti.kernel
    def cp_list_resolve_collision(self, cp_range:ti.template(), cp_list:ti.template()):
        for i in cp_range:
            for k in range(cp_range[i].count):
                j = cp_list[cp_range[i].offset + k]
                self.resolve(i, j)
# <<< collision pair list utils


    # @ti.kernel
    # def reset_state(self):
    #     #alias
    #     grain_field = ti.static(self.grain_field)
        
    #     for i in grain_field:
    #         grain_field[i].force = Vector3(0.0, gravity * grain_field[i].mass, 0.0)


    # @ti.kernel
    # def late_clear_state(self):
    #     gf = ti.static(self.gf)
    #     # remove inactive contact and do compress
    #     for i in gf:
    #         self.remove_inactive_contact(i)


    @ti.kernel
    def update(self, angle: ti.f32):
        """
        Update each particle's position and velocity based on the forces acting on it.
        """
        grain_field = ti.static(self.grain_field)

        for i in grain_field:
            a = grain_field[i].force / grain_field[i].mass
            new_v = grain_field[i].velocity + (grain_field[i].acceleration + a) * dt / 2.0
            new_p = grain_field[i].position + new_v * dt + 0.5 * a * dt**2
            grain_field[i].acceleration = a
            grain_field[i].force = Vector3(-gravity * grain_field[i].mass * ti.sin(angle), 
                                            0., 
                                            gravity * grain_field[i].mass * ti.cos(angle)) 

            
            x = new_p[0]
            y = new_p[1]
            z = new_p[2]
            r = grain_field[i].radius

            if y - r < 0:
                new_p[1] = r
                new_v[1] *= -bounce_coef

            elif y + r > box_length:
                new_p[1] = box_length - r
                new_v[1] *= -bounce_coef

            if x - r < 0:
                new_p[0] = r
                new_v[0] *= -bounce_coef

            elif x + r > box_length:
                new_p[0] = box_length - r
                new_v[0] *= -bounce_coef

            if z - r < 0:
                new_p[2] = r
                new_v[2] *= -bounce_coef

            elif z + r > box_length:
                new_p[2] = box_length - r
                new_v[2] *= -bounce_coef

            grain_field[i].velocity = new_v
            grain_field[i].position = new_p


    @ti.func
    def resolve(self, i, j):
        """
        Examine the distance between the two particles. If they are in contact, apply a force to push them apart.
        """
        grain_field = ti.static(self.grain_field)

        rel_pos = grain_field[j].position - grain_field[i].position
        dist = ti.sqrt(rel_pos[0]**2 + rel_pos[1]**2 + rel_pos[2]**2)
        assert dist > 0, f"dt is large, causes centers to overlap. decrease dt"
        delta = -dist + grain_field[i].radius + grain_field[j].radius  # delta = 2r - dist
        if delta > 0:  # in contact
            normal = rel_pos / dist
            f1 = normal * delta * stiffness
            # Damping force
            M = (grain_field[i].mass * grain_field[j].mass) / (grain_field[i].mass + grain_field[j].mass)
            K = stiffness
            C = 2. * (1. / ti.sqrt(1. + (tm.pi / ti.log(restitution_coef))**2)
                    ) * ti.sqrt(K * M)
            V = (grain_field[j].velocity - grain_field[i].velocity) * normal
            f2 = C * V * normal
            grain_field[i].force += f2 - f1
            grain_field[j].force -= f2 - f1

   
    def run_simulation(self, angle):
        # self.reset_state()
        # Particle-particle 
        # Neighboring search + Contact detection, resolution and evaluation
        self.bpcd.detect_collision(self.grain_field.position)
        ti.sync()

        t_0 = timeit.default_timer()
        self.cp_list_resolve_collision(self.bpcd.get_collision_pair_range(), self.bpcd.get_collision_pair_list())
        ti.sync()
        t_1 = timeit.default_timer()
        self.resolve_time += round((t_1 - t_0) * 10 ** 3, 3)

        t_0 = timeit.default_timer()
        self.update(angle)
        ti.sync()
        t_1 = timeit.default_timer()
        self.update_time += round((t_1 - t_0) * 10 ** 3, 3)

    @ti.kernel
    def half(self, points: ti.template()):
        # box_length = 1
        for i in range(points.shape[0]):
            points[i] = [self.grain_field[i].position[0]/box_length, 
                         self.grain_field[i].position[1]/box_length, 
                         self.grain_field[i].position[2]/box_length]       


    def print_time(self):
        # print("index_time: ", self.bpcd.index_time)
        # print("cd_time: ", self.bpcd.find_collision_time+self.resolve_time)
        # print("index_time: ", self.update_time)

        file1 = open("log3d_radii.txt", "a")  # append mode
        file1.write('%d\n' % num_grains )
        file1.write('%d\n' % num_frames)
        file1.write('%f\n' % gravity)
        file1.write('%f\n' % angular_speed)
        file1.write('%f\n' % restitution_coef)
        file1.write('%f\n' % bounce_coef)
        file1.write('%f\n' % self.bpcd.index_time)
        total_detection_time = self.bpcd.find_collision_time+self.resolve_time
        file1.write('%f\n' % total_detection_time)
        file1.write('%f\n' % self.update_time)
        total_time = self.bpcd.index_time + total_detection_time + self.update_time
        file1.write('%f\n' % total_time)
        file1.close()

    
#=======================================================================
# entrance
#=======================================================================

if __name__ == '__main__':

    solver = DEMSolver()
    domain_min = set_domain_min
    domain_max = set_domain_max
    solver.init_particle_fields(sys.argv[3],domain_min,domain_max)
    print(f"hash table size = {solver.bpcd.hash_table.shape[0]}, cell_size = {solver.bpcd.cell_size}")
    
    # window = ti.ui.Window("Cloth", (800, 800), vsync=True, show_window = False)
    # canvas = window.get_canvas()
    # color  = (0.5, 0.5, 0.5)
    # canvas.set_background_color(color)
    # particles_col = ti.Vector.field(3, ti.f32, shape=num_grains)
    # init_points_col(particles_col)
    # scene = ti.ui.Scene()
    # camera = ti.ui.make_camera()
    # camera.position(1.5, 1.5, 1.5)
    # camera.lookat(0, 0, 0)
    # scene.set_camera(camera)

    frame = 0
    curr_iteration = 0
    while frame < num_frames:
        for _ in range(iterations_per_frame): 
            angle = (curr_iteration * angular_speed) /inv_dt
            solver.run_simulation(angle)
            curr_iteration += 1

        # img_pos = ti.Vector.field(3, ti.f32, shape=num_grains)
        # solver.half(img_pos)
        # scene.point_light(pos=(0.5, 1, 2), color=(1, 1, 1))
        # scene.particles(img_pos, radius=0.0005, color=(0.5, 0, 0))
        # canvas.scene(scene)
        # filename = ('output/%dbunny_%04d.png')% (num_grains,frame)
        # window.save_image(filename)

        frame += 1
        #print(f"solved steps: {frame}")

    solver.print_time()
