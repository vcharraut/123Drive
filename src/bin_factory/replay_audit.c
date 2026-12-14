// Replays every controllable vehicle of a 123Drive binary from its own log and reports the infractions that
// Macadam's simulator gives it: a port of Macadam's scripts/replay_audit.py and of the simulator code that script
// runs (ported from macadam/sim at 78f38692; parity checked at 04a21991a). Functions keep Macadam's names and
// arithmetic, so a diff against sim.h, state.h, map.h and map_io.h shows what to update when the simulator changes.
// replay_audit.py compiles and calls it.
//
// Only what the audit reaches is ported: log population, every agent on the replay controller, scored
// controllable agents, eval mode, dt 0.1 s, route goals rolled with a 12 m radius, lights and stop signs on,
// every infraction behavior "ignore", priority-to-the-right and yield signs off.

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#if defined(__SSE__)
#include <xmmintrin.h>
#endif

// constants.h
#define VEHICLE 1
#define CYCLIST 3
#define UNKNOWN 0
#define MAP_LAYER_LANE 0
#define MAP_LAYER_ROAD_EDGE 8
#define TRAFFIC_CONTROL_TYPE_TRAFFIC_LIGHT 1
#define TRAFFIC_CONTROL_TYPE_STOP_SIGN 2
#define TRAFFIC_CONTROL_STATE_RED 1
#define AGENT_SIM_STATUS_ABSENT 0
#define AGENT_SIM_STATUS_ACTIVE 1
#define AGENT_SIM_STATUS_STOPPED 2
#define AGENT_SIM_STATUS_REMOVED 3
#define EGO_IDX 0
#define INVALID_POSITION -10000.0f
#define PI_F ((float) M_PI)
#define TWO_PI (2.0f * PI_F)
#define LOG_DT_TOLERANCE_SECONDS 1e-6f
#define LATE_ENTRY_EGO_MAX_OFFSET_METERS 5.0f
#define LATE_ENTRY_EGO_MAX_HEADING_ERROR_RAD 0.35f
#define SWEEP_MAX_YAW_RAD 0.5f
#define COLLISION_SKIP_DISP_M 0.1f
#define COLLISION_PAIR_MARGIN_M 0.5f
#define COLLISION_CIRCLE_SLACK_M 1e-4f
#define STOP_LINE_DIST_SQ (10.0f * 10.0f)
#define STOP_LINE_EXTENSION_FACTOR 1.5f
#define STOP_LINE_HEADING_THRESHOLD (PI_F / 4.0f)
#define STOP_SIGN_HEADING_TOLERANCE_RADIANS 1e-5f
#define STOP_SIGN_TRIGGER_DEPTH_M 5.0f
#define RED_LIGHT_DIST_SQ (30.0f * 30.0f)
#define RED_LIGHT_LATERAL_EXTENSION_M 15.0f
#define RED_LIGHT_TAIL_CLEARANCE_M 1.0f
#define GRID_CELL_SIZE 5.0f
#define MAX_GRID_CELL_COUNT 100000000
#define Z_BUFFER 3.0f
#define MAX_GOALS 20
#define MAX_ROUTE_LENGTH 64
#define ROUTE_EXIT_MAX_CANDIDATES 5
#define WHEELBASE_LENGTH_RATIO 0.6f
#define AGENT_STOPPED_SPEED_THRESHOLD 0.2f
#define CELL_FLAG_HAS_5X5_ENTITIES 1u

// map_io.h
#define MAP_MAGIC "123DRIVE"
#define MAP_TAG_BYTES 8
#define MAP_HEADER_BYTES 16
#define MAP_DIRECTORY_ENTRY_BYTES 32
#define MAP_ALIGNMENT 8
#define MAP_TRACK_FLOAT_CHANNELS 9
#define MAP_TRACK_ZERO_Z 8
#define MAP_TRACK_FRAME_OVERRIDE 16
#define MAP_TRACK_Z_CHANNEL 2
#define MAP_TRACK_LENGTH_CHANNEL 6
#define MAP_TRACK_CONSTANT_LENGTH 1
#define MAP_ROAD_ZERO_Z 1
#define MAP_STOP_LINE_FLOATS 6
#define MAP_ROUTE_SPAN_TOLERANCE_METERS 0.01f

// The audit's env settings: replay_audit.py's overrides on Macadam's default config
#define INIT_STEP 1
#define ENV_DT 0.1f
#define SCENARIO_LENGTH 9600 // MAX_EVAL_STEPS
#define MAX_AGENTS 1024
#define NUM_GOALS 3
#define MIN_GOAL_SPACING_M 20.0f
#define MAX_GOAL_SPACING_M 60.0f
#define GOAL_RADIUS_M 12.0f
// DriveEnv(seed=1) seeds each scene with its second numpy draw, int(default_rng(1).integers(0, 2**63))
#define SCENE_SEED 8766480278738261043ULL

enum { COLLISION_IDX, OFFROAD_IDX, RED_LIGHT_IDX, STOP_SIGN_IDX, REACHED_GOAL_IDX, NUM_METRICS };
#define EVENT_REMOVED_AT_RESET 4

static const signed char METRICS_5X5_OFFSETS[25][2] = {
    {0, 0},   {-1, -1}, {0, -1}, {1, -1}, {-1, 0}, {1, 0},   {-1, 1}, {0, 1},  {1, 1},
    {-2, -2}, {-1, -2}, {0, -2}, {1, -2}, {2, -2}, {-2, -1}, {2, -1}, {-2, 0}, {2, 0},
    {-2, 1},  {2, 1},   {-2, 2}, {-1, 2}, {0, 2},  {1, 2},   {2, 2},
};

typedef struct Rng {
    uint64_t s[4];
} Rng;

typedef struct Agent {
    int id;
    int type;
    int sim_status;
    float sim_x, sim_y, sim_z, sim_heading, cos_heading, sin_heading;
    float prev_x, prev_y, prev_cos_heading, prev_sin_heading;
    float sim_vx, sim_vy, sim_speed, sim_speed_signed;
    float sim_length, sim_width, sim_height, radius, wheelbase;
    float metrics_array[NUM_METRICS];
    int stop_sign_stopped_idx;
    int current_route_idx;
    int goal_count;
    int current_goal_idx;
    float current_goal_x, current_goal_y, current_goal_z;
    float list_goal_x[MAX_GOALS], list_goal_y[MAX_GOALS], list_goal_z[MAX_GOALS];
    int list_goal_lane[MAX_GOALS];
    int route_length;
    int *route;
    float *route_entry_s;
    float *route_exit_s;
    int trajectory_size;
    float *log_trajectory_x, *log_trajectory_y, *log_trajectory_z, *log_heading;
    float *log_velocity_x, *log_velocity_y, *log_length, *log_width, *log_height;
    int *log_valid;
} Agent;

typedef struct RoadPolyline {
    int id;
    int layer;
    int type;
    int segment_size;
    float *x, *y, *z;
    float *cum_lengths;
    float length;
    int num_exits;
    int *exit_lanes;
} RoadPolyline;

typedef struct TrafficControlElement {
    int type;
    float stop_line[MAP_STOP_LINE_FLOATS];
    float heading;
    int state_size;
    int *states;
    int num_controlled_lanes;
    int *controlled_lanes;
} TrafficControlElement;

typedef struct GridRoadEdge {
    float x0, y0, x1, y1;
} GridRoadEdge;

typedef struct GridCellMetrics {
    float edge_aabb[4];
    int edge_start, edge_end;
    uint16_t inner_edge_mask;
    float outer_edge_margin;
    unsigned int flags;
} GridCellMetrics;

typedef struct GridMap {
    float top_left_x, top_left_y, bottom_right_x, bottom_right_y;
    int grid_cols, grid_rows;
    bool has_nonzero_z;
    int *cell_entities_start;
    GridCellMetrics *cell_metrics;
    GridRoadEdge *cell_edges;
    float *cell_edge_z0;
} GridMap;

typedef struct Drive {
    int log_length;
    float log_dt;
    int num_total_agents;
    int num_agents; // Scored slots first, then replayed background
    int ego_agent_idx;
    Agent *agents;
    int num_road_polylines;
    RoadPolyline *road_polylines;
    int num_traffic_elements;
    TrafficControlElement *traffic_elements;
    GridMap grid_map;
    int timestep;
    bool late_entry_open;
    Rng rng_state;
    int active_red_tc_count;
    int *active_red_tc_idx;
    float *active_red_tc_x, *active_red_tc_y;
    int active_stop_sign_count;
    int *active_stop_sign_idx;
    float *active_stop_sign_x, *active_stop_sign_y;
} Drive;

// datatypes.h
static inline uint64_t splitmix64_next(uint64_t *state) {
    uint64_t z = (*state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static inline void rng_seed(Rng *rng, uint64_t seed) {
    uint64_t splitmix_state = seed;
    rng->s[0] = splitmix64_next(&splitmix_state);
    rng->s[1] = splitmix64_next(&splitmix_state);
    rng->s[2] = splitmix64_next(&splitmix_state);
    rng->s[3] = splitmix64_next(&splitmix_state);
}

static inline uint64_t rng_rotl64(const uint64_t x, int k) {
    return (x << k) | (x >> (64 - k));
}

static inline uint64_t rng_next(Rng *rng) {
    uint64_t *s = rng->s;
    const uint64_t result = rng_rotl64(s[0] + s[3], 23) + s[0];
    const uint64_t t = s[1] << 17;
    s[2] ^= s[0];
    s[3] ^= s[1];
    s[1] ^= s[2];
    s[0] ^= s[3];
    s[2] ^= t;
    s[3] = rng_rotl64(s[3], 45);
    return result;
}

static inline float rng_uniform_f32(Rng *rng) {
    return (float) (rng_next(rng) >> 40) * (1.0f / 16777216.0f);
}

static inline int rng_below(Rng *rng, int upper_exclusive) {
    uint32_t range = (uint32_t) upper_exclusive;
    uint64_t m = (uint64_t) (uint32_t) (rng_next(rng) >> 32) * (uint64_t) range;
    uint32_t l = (uint32_t) m;
    if (l < range) {
        uint32_t reject_below = (uint32_t) (0u - range) % range;
        while (l < reject_below) {
            m = (uint64_t) (uint32_t) (rng_next(rng) >> 32) * (uint64_t) range;
            l = (uint32_t) m;
        }
    }
    return (int) (m >> 32);
}

static inline int is_road_lane(int layer) {
    return layer == MAP_LAYER_LANE;
}

static inline int is_road_edge(int layer) {
    return layer == MAP_LAYER_ROAD_EDGE;
}

static inline int is_agent_in_scene(const Agent *agent) {
    return agent->sim_status == AGENT_SIM_STATUS_ACTIVE || agent->sim_status == AGENT_SIM_STATUS_STOPPED;
}

// state.h
static inline float fast_minf(float a, float b) {
#if defined(__SSE__)
    return _mm_cvtss_f32(_mm_min_ss(_mm_set_ss(a), _mm_set_ss(b)));
#else
    return a < b ? a : b;
#endif
}

static inline float fast_maxf(float a, float b) {
#if defined(__SSE__)
    return _mm_cvtss_f32(_mm_max_ss(_mm_set_ss(a), _mm_set_ss(b)));
#else
    return a > b ? a : b;
#endif
}

static float compute_euclidean_distance(float x1, float y1, float x2, float y2) {
    float dx = x2 - x1;
    float dy = y2 - y1;
    return sqrtf(dx * dx + dy * dy);
}

static inline float compute_point_to_segment_distance_sq(float px, float py, float x0, float y0, float x1, float y1) {
    float dx = x1 - x0;
    float dy = y1 - y0;
    float seg_len_sq = dx * dx + dy * dy;
    float t = 0.0f;
    if (seg_len_sq > 1e-6f) {
        t = ((px - x0) * dx + (py - y0) * dy) / seg_len_sq;
        t = fast_maxf(0.0f, fast_minf(1.0f, t));
    }
    float ex = x0 + t * dx - px;
    float ey = y0 + t * dy - py;
    return ex * ex + ey * ey;
}

static inline float clip(float value, float min, float max) {
#if defined(__SSE__)
    __m128 clamped = _mm_max_ss(_mm_set_ss(min), _mm_set_ss(value));
    return _mm_cvtss_f32(_mm_min_ss(_mm_set_ss(max), clamped));
#else
    return value < min ? min : (value > max ? max : value);
#endif
}

static inline float normalize_heading(float heading) {
    if (heading >= TWO_PI || heading <= -TWO_PI) {
        heading = fmodf(heading, TWO_PI);
    }
    if (heading > PI_F) {
        heading -= TWO_PI;
    } else if (heading < -PI_F) {
        heading += TWO_PI;
    }
    return heading;
}

static inline float compute_heading_diff(float heading1, float heading2) {
    return normalize_heading(heading1 - heading2);
}

static float sample_uniform(Rng *rng_state, float min_val, float max_val) {
    return min_val + rng_uniform_f32(rng_state) * (max_val - min_val);
}

static void reset_agent_state(Agent *agent) {
    memset(agent->metrics_array, 0, sizeof(agent->metrics_array));
    agent->sim_status = AGENT_SIM_STATUS_ABSENT;
    agent->current_route_idx = 0;
    agent->stop_sign_stopped_idx = -1;
}

static void copy_pose_to_prev(Agent *agent) {
    agent->prev_x = agent->sim_x;
    agent->prev_y = agent->sim_y;
    agent->prev_cos_heading = agent->cos_heading;
    agent->prev_sin_heading = agent->sin_heading;
}

static inline void update_agent_box_geometry(Agent *agent) {
    agent->radius = 0.5f * sqrtf(agent->sim_length * agent->sim_length + agent->sim_width * agent->sim_width);
    agent->wheelbase = WHEELBASE_LENGTH_RATIO * agent->sim_length;
}

static inline void terminate_agent(Agent *agent, int terminal_status) {
    if (terminal_status > agent->sim_status) {
        agent->sim_status = terminal_status;
    }
}

static inline void update_agent_speed(Agent *agent) {
    float speed = sqrtf(agent->sim_vx * agent->sim_vx + agent->sim_vy * agent->sim_vy);
    float v_dot_heading = agent->sim_vx * agent->cos_heading + agent->sim_vy * agent->sin_heading;
    agent->sim_speed = speed;
    agent->sim_speed_signed = copysignf(speed, v_dot_heading);
}

static inline void project_vector_to_local(
    float world_vec_x,
    float world_vec_y,
    float cos_heading,
    float sin_heading,
    float *local_x,
    float *local_y) {
    *local_x = world_vec_x * cos_heading + world_vec_y * sin_heading;
    *local_y = -world_vec_x * sin_heading + world_vec_y * cos_heading;
}

static inline void project_point_to_ego_frame(
    const Agent *ego,
    float world_x,
    float world_y,
    float *rel_x,
    float *rel_y) {
    float world_vec_x = world_x - ego->sim_x;
    float world_vec_y = world_y - ego->sim_y;
    project_vector_to_local(world_vec_x, world_vec_y, ego->cos_heading, ego->sin_heading, rel_x, rel_y);
}

static inline bool has_heading_glitch(const Agent *agent) {
    // Every audited agent replays its log
    float cos_yaw = agent->prev_cos_heading * agent->cos_heading + agent->prev_sin_heading * agent->sin_heading;
    return cos_yaw < cosf(SWEEP_MAX_YAW_RAD);
}

static inline void project_point_to_prev_ego_frame(const Agent *ego, float world_x, float world_y, float local[2]) {
    bool use_prev_heading = !has_heading_glitch(ego);
    project_vector_to_local(
        world_x - ego->prev_x,
        world_y - ego->prev_y,
        use_prev_heading ? ego->prev_cos_heading : ego->cos_heading,
        use_prev_heading ? ego->prev_sin_heading : ego->sin_heading,
        &local[0],
        &local[1]);
}

static void compute_agent_corners(const Agent *agent, bool use_prev_pose, float corners[4][2]) {
    static const float offsets[4][2] = {{1, 1}, {1, -1}, {-1, -1}, {-1, 1}};
    float x = use_prev_pose ? agent->prev_x : agent->sim_x;
    float y = use_prev_pose ? agent->prev_y : agent->sim_y;
    bool use_prev_heading = use_prev_pose && !has_heading_glitch(agent);
    float cos_h = use_prev_heading ? agent->prev_cos_heading : agent->cos_heading;
    float sin_h = use_prev_heading ? agent->prev_sin_heading : agent->sin_heading;
    float half_l = agent->sim_length / 2.0f;
    float half_w = agent->sim_width / 2.0f;
    for (int i = 0; i < 4; i++) {
        corners[i][0] = x + (offsets[i][0] * half_l * cos_h - offsets[i][1] * half_w * sin_h);
        corners[i][1] = y + (offsets[i][0] * half_l * sin_h + offsets[i][1] * half_w * cos_h);
    }
}

static bool check_segment_intersects_aabb(float p0[2], float p1[2], float half_l, float half_w) {
    float dx = p1[0] - p0[0];
    float dy = p1[1] - p0[1];
    float t0 = 0.0f;
    float t1 = 1.0f;
    float p[4] = {-dx, dx, -dy, dy};
    float q[4] = {p0[0] + half_l, half_l - p0[0], p0[1] + half_w, half_w - p0[1]};
    for (int i = 0; i < 4; i++) {
        if (p[i] == 0.0f && q[i] < 0.0f) {
            return false;
        }
        if (p[i] == 0.0f) {
            continue;
        }
        float r = q[i] / p[i];
        if ((p[i] < 0.0f && r > t1) || (p[i] > 0.0f && r < t0)) {
            return false;
        }
        t0 = p[i] < 0.0f && r > t0 ? r : t0;
        t1 = p[i] > 0.0f && r < t1 ? r : t1;
    }
    return true;
}

typedef struct MovingBoxAabb {
    float min_x;
    float max_x;
    float min_y;
    float max_y;
} MovingBoxAabb;

static inline MovingBoxAabb compute_moving_box_aabb(const Agent *agent) {
    float pad = 0.5f * (agent->sim_length + agent->sim_width) + 1e-3f;
    return (MovingBoxAabb) {
        fast_minf(agent->prev_x, agent->sim_x) - pad,
        fast_maxf(agent->prev_x, agent->sim_x) + pad,
        fast_minf(agent->prev_y, agent->sim_y) - pad,
        fast_maxf(agent->prev_y, agent->sim_y) + pad,
    };
}

static inline bool segment_may_hit_moving_box_aabb(float ax, float ay, float bx, float by, const MovingBoxAabb *aabb) {
    return fast_maxf(ax, bx) >= aabb->min_x && fast_minf(ax, bx) <= aabb->max_x && fast_maxf(ay, by) >= aabb->min_y
        && fast_minf(ay, by) <= aabb->max_y;
}

static bool check_segment_crosses_moving_box(float ax, float ay, float bx, float by, Agent *agent) {
    float half_length = agent->sim_length / 2.0f, half_width = agent->sim_width / 2.0f;
    float a_cur[2], b_cur[2];
    project_point_to_ego_frame(agent, ax, ay, &a_cur[0], &a_cur[1]);
    project_point_to_ego_frame(agent, bx, by, &b_cur[0], &b_cur[1]);
    if (check_segment_intersects_aabb(a_cur, b_cur, half_length, half_width)) {
        return true;
    }
    bool stationary = agent->prev_x == agent->sim_x && agent->prev_y == agent->sim_y
        && agent->prev_cos_heading == agent->cos_heading && agent->prev_sin_heading == agent->sin_heading;
    if (stationary) {
        return false;
    }
    float a_prev[2], b_prev[2];
    project_point_to_prev_ego_frame(agent, ax, ay, a_prev);
    project_point_to_prev_ego_frame(agent, bx, by, b_prev);
    if (check_segment_intersects_aabb(a_prev, b_prev, half_length, half_width)
        || check_segment_intersects_aabb(a_prev, a_cur, half_length, half_width)
        || check_segment_intersects_aabb(b_prev, b_cur, half_length, half_width)) {
        return true;
    }

    float swept_quad[4][2]
        = {{a_prev[0], a_prev[1]}, {b_prev[0], b_prev[1]}, {b_cur[0], b_cur[1]}, {a_cur[0], a_cur[1]}};
    bool has_positive_cross = false;
    bool has_negative_cross = false;
    float quad_twice_area = 0.0f;
    for (int i = 0; i < 4; i++) {
        int j = (i + 1) % 4;
        float edge_x = swept_quad[j][0] - swept_quad[i][0];
        float edge_y = swept_quad[j][1] - swept_quad[i][1];
        float cross = edge_x * -swept_quad[i][1] - edge_y * -swept_quad[i][0];
        has_positive_cross = has_positive_cross || cross > 0.0f;
        has_negative_cross = has_negative_cross || cross < 0.0f;
        quad_twice_area += swept_quad[i][0] * swept_quad[j][1] - swept_quad[j][0] * swept_quad[i][1];
    }
    return fabsf(quad_twice_area) >= 2.0f * agent->sim_length * agent->sim_width
        && has_positive_cross != has_negative_cross;
}

static bool check_obb_collision(Agent *car1, Agent *car2) {
    float car1_top = car1->sim_z + car1->sim_height;
    float car2_top = car2->sim_z + car2->sim_height;
    if (car1_top < car2->sim_z || car2_top < car1->sim_z) {
        return false;
    }

    float car1_corners[4][2], car2_corners[4][2];
    compute_agent_corners(car1, false, car1_corners);
    compute_agent_corners(car2, false, car2_corners);
    float axes[4][2]
        = {{car1->cos_heading, car1->sin_heading},
           {-car1->sin_heading, car1->cos_heading},
           {car2->cos_heading, car2->sin_heading},
           {-car2->sin_heading, car2->cos_heading}};

    for (int i = 0; i < 4; i++) {
        float min1 = INFINITY, max1 = -INFINITY;
        float min2 = INFINITY, max2 = -INFINITY;
        for (int j = 0; j < 4; j++) {
            float proj1 = car1_corners[j][0] * axes[i][0] + car1_corners[j][1] * axes[i][1];
            min1 = fast_minf(min1, proj1);
            max1 = fast_maxf(max1, proj1);
            float proj2 = car2_corners[j][0] * axes[i][0] + car2_corners[j][1] * axes[i][1];
            min2 = fast_minf(min2, proj2);
            max2 = fast_maxf(max2, proj2);
        }
        if (max1 < min2 || min1 > max2) {
            return false;
        }
    }
    return true;
}

// map.h
static int get_grid_index(Drive *env, float x1, float y1) {
    if (env->grid_map.top_left_x >= env->grid_map.bottom_right_x
        || env->grid_map.bottom_right_y >= env->grid_map.top_left_y) {
        return -1;
    }
    float rel_x = x1 - env->grid_map.top_left_x;
    float rel_y = y1 - env->grid_map.bottom_right_y;
    int grid_x = (int) (rel_x / GRID_CELL_SIZE);
    int grid_y = (int) (rel_y / GRID_CELL_SIZE);
    if (grid_x < 0 || grid_x >= env->grid_map.grid_cols || grid_y < 0 || grid_y >= env->grid_map.grid_rows) {
        return -1;
    }
    return (grid_y * env->grid_map.grid_cols) + grid_x;
}

static float compute_lane_progress_pass(
    const RoadPolyline *lane,
    float pos_x,
    float pos_y,
    float cos_heading,
    float sin_heading,
    bool check_heading,
    float *best_dist_sq_out) {
    float best_progress = 0.0f;
    float best_dist_sq = 1e30f;
    int seg_count = lane->segment_size - 1;
    const float *lx = lane->x;
    const float *ly = lane->y;
    const float *cum = lane->cum_lengths;
    for (int i = 0; i < seg_count; i++) {
        float x0 = lx[i];
        float y0 = ly[i];
        float dx = lx[i + 1] - x0;
        float dy = ly[i + 1] - y0;
        float seg_len_sq = dx * dx + dy * dy;
        float seg_s = cum[i + 1] - cum[i];
        if (seg_len_sq <= 1e-6f || seg_s <= 1e-6f || (check_heading && dx * cos_heading + dy * sin_heading < 0.0f)) {
            continue;
        }
        float t = ((pos_x - x0) * dx + (pos_y - y0) * dy) / seg_len_sq;
        t = fmaxf(0.0f, fminf(1.0f, t));
        float ex = pos_x - (x0 + t * dx);
        float ey = pos_y - (y0 + t * dy);
        float dist_sq = ex * ex + ey * ey;
        if (dist_sq < best_dist_sq) {
            best_dist_sq = dist_sq;
            best_progress = cum[i] + t * seg_s;
        }
    }
    *best_dist_sq_out = best_dist_sq;
    return best_progress;
}

static float compute_lane_progress(
    RoadPolyline *lane,
    float pos_x,
    float pos_y,
    float cos_heading,
    float sin_heading,
    bool align_heading,
    float *out_dist_sq) {
    float best_dist_sq = 1e30f;
    float best_progress
        = compute_lane_progress_pass(lane, pos_x, pos_y, cos_heading, sin_heading, align_heading, &best_dist_sq);
    if (align_heading && best_dist_sq >= 1e30f) {
        best_progress = compute_lane_progress_pass(lane, pos_x, pos_y, cos_heading, sin_heading, false, &best_dist_sq);
    }
    if (out_dist_sq != NULL) {
        *out_dist_sq = best_dist_sq;
    }
    return best_progress;
}

static int lane_point_at_s(const RoadPolyline *lane, float s_meters, float *x, float *y, float *z) {
    int lo = 1;
    int hi = lane->segment_size - 1;
    while (lo < hi) {
        int mid = lo + (hi - lo) / 2;
        if (lane->cum_lengths[mid] >= s_meters) {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    int end_vertex_idx = lo;
    int start_vertex_idx = end_vertex_idx - 1;
    float start_vertex_s_meters = lane->cum_lengths[start_vertex_idx];
    float segment_span_meters = lane->cum_lengths[end_vertex_idx] - start_vertex_s_meters;
    float interp_frac = clip((s_meters - start_vertex_s_meters) / segment_span_meters, 0.0f, 1.0f);
    *x = lane->x[start_vertex_idx] + interp_frac * (lane->x[end_vertex_idx] - lane->x[start_vertex_idx]);
    *y = lane->y[start_vertex_idx] + interp_frac * (lane->y[end_vertex_idx] - lane->y[start_vertex_idx]);
    *z = lane->z[start_vertex_idx] + interp_frac * (lane->z[end_vertex_idx] - lane->z[start_vertex_idx]);
    return start_vertex_idx;
}

static inline float box_chebyshev_gap(
    float ax0,
    float ax1,
    float ay0,
    float ay1,
    float bx0,
    float bx1,
    float by0,
    float by1) {
    float gx = fast_maxf(0.0f, fast_maxf(bx0 - ax1, ax0 - bx1));
    float gy = fast_maxf(0.0f, fast_maxf(by0 - ay1, ay0 - by1));
    return fast_maxf(gx, gy);
}

static void init_grid_cell_metrics_one(GridMap *grid_map, int cx, int cy) {
    const int cols = grid_map->grid_cols;
    const int rows = grid_map->grid_rows;
    float cell_min_x = grid_map->top_left_x + (float) cx * GRID_CELL_SIZE;
    float cell_max_x = cell_min_x + GRID_CELL_SIZE;
    float cell_min_y = grid_map->bottom_right_y + (float) cy * GRID_CELL_SIZE;
    float cell_max_y = cell_min_y + GRID_CELL_SIZE;
    uint16_t inner_edge_mask = 0u;
    float outer_edge_margin = INFINITY;
    int ent_5x5 = 0;
    for (int k = 0; k < 25; k++) {
        int nx = cx + METRICS_5X5_OFFSETS[k][0];
        int ny = cy + METRICS_5X5_OFFSETS[k][1];
        if ((unsigned int) nx >= (unsigned int) cols || (unsigned int) ny >= (unsigned int) rows) {
            continue;
        }
        int nidx = ny * cols + nx;
        ent_5x5 += grid_map->cell_entities_start[nidx + 1] - grid_map->cell_entities_start[nidx];
        const GridCellMetrics *ncm = &grid_map->cell_metrics[nidx];
        bool has_e = ncm->edge_start < ncm->edge_end;
        if (k < 9) {
            inner_edge_mask |= has_e ? (uint16_t) (1u << k) : 0u;
            continue;
        }
        if (has_e) {
            float d = box_chebyshev_gap(
                cell_min_x,
                cell_max_x,
                cell_min_y,
                cell_max_y,
                ncm->edge_aabb[0],
                ncm->edge_aabb[1],
                ncm->edge_aabb[2],
                ncm->edge_aabb[3]);
            outer_edge_margin = fast_minf(outer_edge_margin, d);
        }
    }
    GridCellMetrics *cm = &grid_map->cell_metrics[cy * cols + cx];
    cm->inner_edge_mask = inner_edge_mask;
    cm->outer_edge_margin = outer_edge_margin < INFINITY ? outer_edge_margin - 1e-3f : INFINITY;
    cm->flags = ent_5x5 > 0 ? CELL_FLAG_HAS_5X5_ENTITIES : 0u;
}

static inline int is_road_grid_candidate(int layer) {
    return is_road_lane(layer) || is_road_edge(layer);
}

// init_grid_map and init_grid_road_csr, keeping the road edges and entity counts that offroad reads
static int init_grid_map(Drive *env) {
    GridMap *grid_map = &env->grid_map;
    float top_left_x = 0.0f, top_left_y = 0.0f, bottom_right_x = 0.0f, bottom_right_y = 0.0f;
    bool first_valid_point = false;
    bool has_nonzero_z = false;
    for (int i = 0; i < env->num_road_polylines; i++) {
        if (!is_road_grid_candidate(env->road_polylines[i].layer)) {
            continue;
        }
        RoadPolyline *element = &env->road_polylines[i];
        for (int j = 0; j < element->segment_size; j++) {
            float x = element->x[j];
            float y = element->y[j];
            bool valid = x != INVALID_POSITION && y != INVALID_POSITION;
            top_left_x = !valid ? top_left_x : first_valid_point ? fminf(top_left_x, x) : x;
            bottom_right_x = !valid ? bottom_right_x : first_valid_point ? fmaxf(bottom_right_x, x) : x;
            top_left_y = !valid ? top_left_y : first_valid_point ? fmaxf(top_left_y, y) : y;
            bottom_right_y = !valid ? bottom_right_y : first_valid_point ? fminf(bottom_right_y, y) : y;
            has_nonzero_z = has_nonzero_z || (valid && element->z[j] != 0.0f);
            first_valid_point = first_valid_point || valid;
        }
    }
    grid_map->top_left_x = top_left_x;
    grid_map->top_left_y = top_left_y;
    grid_map->bottom_right_x = bottom_right_x;
    grid_map->bottom_right_y = bottom_right_y;
    grid_map->has_nonzero_z = has_nonzero_z;

    float grid_width = bottom_right_x - top_left_x;
    float grid_height = top_left_y - bottom_right_y;
    if (!first_valid_point || !isfinite(grid_width) || !isfinite(grid_height)) {
        return -1;
    }
    grid_map->grid_cols = ceilf(grid_width / GRID_CELL_SIZE);
    grid_map->grid_rows = ceilf(grid_height / GRID_CELL_SIZE);
    long long grid_cell_count_wide = (long long) grid_map->grid_cols * (long long) grid_map->grid_rows;
    if (grid_map->grid_cols < 1 || grid_map->grid_rows < 1 || grid_cell_count_wide > MAX_GRID_CELL_COUNT) {
        return -1;
    }
    int grid_cell_count = (int) grid_cell_count_wide;

    // Entities per cell by segment midpoint; road edges listed per cell in the same row-major order
    grid_map->cell_entities_start = calloc((size_t) grid_cell_count + 1, sizeof(int));
    grid_map->cell_metrics = calloc((size_t) grid_cell_count, sizeof(GridCellMetrics));
    int *edge_counts = calloc((size_t) grid_cell_count, sizeof(int));
    if (grid_map->cell_entities_start == NULL || grid_map->cell_metrics == NULL || edge_counts == NULL) {
        free(edge_counts);
        return -1;
    }
    int edge_total = 0;
    for (int i = 0; i < env->num_road_polylines; i++) {
        const RoadPolyline *element = &env->road_polylines[i];
        if (!is_road_grid_candidate(element->layer)) {
            continue;
        }
        for (int j = 0; j < element->segment_size - 1; j++) {
            float x_center = (element->x[j] + element->x[j + 1]) / 2;
            float y_center = (element->y[j] + element->y[j + 1]) / 2;
            int grid_index = get_grid_index(env, x_center, y_center);
            if (grid_index == -1) {
                continue;
            }
            grid_map->cell_entities_start[grid_index + 1]++;
            edge_counts[grid_index] += is_road_edge(element->layer);
            edge_total += is_road_edge(element->layer);
        }
    }
    for (int cell_idx = 0; cell_idx < grid_cell_count; cell_idx++) {
        grid_map->cell_entities_start[cell_idx + 1] += grid_map->cell_entities_start[cell_idx];
        GridCellMetrics *cm = &grid_map->cell_metrics[cell_idx];
        cm->edge_start = cell_idx == 0 ? 0 : grid_map->cell_metrics[cell_idx - 1].edge_end;
        cm->edge_end = cm->edge_start + edge_counts[cell_idx];
        edge_counts[cell_idx] = cm->edge_start; // Now the insert position
    }
    grid_map->cell_edges = malloc(((size_t) edge_total + 1) * sizeof(GridRoadEdge));
    grid_map->cell_edge_z0 = malloc(((size_t) edge_total + 1) * sizeof(float));
    if (grid_map->cell_edges == NULL || grid_map->cell_edge_z0 == NULL) {
        free(edge_counts);
        return -1;
    }
    for (int i = 0; i < env->num_road_polylines; i++) {
        const RoadPolyline *element = &env->road_polylines[i];
        if (!is_road_edge(element->layer)) {
            continue;
        }
        for (int g = 0; g < element->segment_size - 1; g++) {
            float x_center = (element->x[g] + element->x[g + 1]) / 2;
            float y_center = (element->y[g] + element->y[g + 1]) / 2;
            int grid_index = get_grid_index(env, x_center, y_center);
            if (grid_index == -1) {
                continue;
            }
            int edge_idx = edge_counts[grid_index]++;
            grid_map->cell_edges[edge_idx]
                = (GridRoadEdge) {element->x[g], element->y[g], element->x[g + 1], element->y[g + 1]};
            grid_map->cell_edge_z0[edge_idx] = element->z[g];
        }
    }
    free(edge_counts);

    // init_grid_cell_aabbs
    for (int cell_idx = 0; cell_idx < grid_cell_count; cell_idx++) {
        GridCellMetrics *cm = &grid_map->cell_metrics[cell_idx];
        float emin_x = INFINITY, emax_x = -INFINITY, emin_y = INFINITY, emax_y = -INFINITY;
        for (int i = cm->edge_start; i < cm->edge_end; i++) {
            const GridRoadEdge *edge = &grid_map->cell_edges[i];
            emin_x = fast_minf(emin_x, fast_minf(edge->x0, edge->x1));
            emax_x = fast_maxf(emax_x, fast_maxf(edge->x0, edge->x1));
            emin_y = fast_minf(emin_y, fast_minf(edge->y0, edge->y1));
            emax_y = fast_maxf(emax_y, fast_maxf(edge->y0, edge->y1));
        }
        cm->edge_aabb[0] = emin_x;
        cm->edge_aabb[1] = emax_x;
        cm->edge_aabb[2] = emin_y;
        cm->edge_aabb[3] = emax_y;
    }
    for (int cy = 0; cy < grid_map->grid_rows; cy++) {
        for (int cx = 0; cx < grid_map->grid_cols; cx++) {
            init_grid_cell_metrics_one(grid_map, cx, cy);
        }
    }
    return 0;
}

// sim.h: route goals
typedef struct RoutePoint {
    int cursor_idx;
    int lane_idx;
    float s_on_lane;
    float x;
    float y;
    float z;
} RoutePoint;

typedef struct GoalList {
    float x[MAX_GOALS];
    float y[MAX_GOALS];
    float z[MAX_GOALS];
    int lane[MAX_GOALS];
} GoalList;

static int pick_random_exit_lane(
    Rng *rng_state,
    RoadPolyline *road_polylines,
    int lane_idx,
    const int *route,
    int route_length) {
    RoadPolyline *lane = &road_polylines[lane_idx];
    int exits[ROUTE_EXIT_MAX_CANDIDATES];
    int fresh_exits[ROUTE_EXIT_MAX_CANDIDATES];
    int num_exits = 0;
    int num_fresh_exits = 0;
    for (int e = 0; e < lane->num_exits; e++) {
        int ex = lane->exit_lanes[e];
        if (ex == -1) {
            continue;
        }
        exits[num_exits++] = ex;
        bool in_route = false;
        for (int r = 0; r < route_length && !in_route; r++) {
            in_route = route[r] == ex;
        }
        if (!in_route) {
            fresh_exits[num_fresh_exits++] = ex;
        }
        if (num_exits >= ROUTE_EXIT_MAX_CANDIDATES) {
            break;
        }
    }
    if (num_exits == 0) {
        return -1;
    }
    if (num_fresh_exits > 0) {
        return fresh_exits[rng_below(rng_state, num_fresh_exits)];
    }
    return exits[rng_below(rng_state, num_exits)];
}

static bool route_point_at_distance(Drive *env, const Agent *route_agent, float distance_meters, RoutePoint *point) {
    int cursor_idx = point->cursor_idx;
    int current_lane_idx = route_agent != NULL ? route_agent->route[cursor_idx] : cursor_idx;
    int max_lane_hops = route_agent != NULL ? route_agent->route_length : MAX_ROUTE_LENGTH;
    float remaining_distance_meters = distance_meters;
    float s_on_lane = point->s_on_lane;

    for (int lane_hop = 0; lane_hop < max_lane_hops; lane_hop++) {
        RoadPolyline *lane = &env->road_polylines[current_lane_idx];
        float lane_end_s = route_agent != NULL ? route_agent->route_exit_s[cursor_idx] : lane->length;
        float lane_remaining_meters = lane_end_s - s_on_lane;
        if (remaining_distance_meters <= lane_remaining_meters) {
            float target_s_meters = s_on_lane + remaining_distance_meters;
            lane_point_at_s(lane, target_s_meters, &point->x, &point->y, &point->z);
            point->lane_idx = current_lane_idx;
            point->cursor_idx = route_agent != NULL ? cursor_idx : current_lane_idx;
            point->s_on_lane = target_s_meters;
            return true;
        }

        remaining_distance_meters -= lane_remaining_meters;
        cursor_idx++;
        if (route_agent != NULL && cursor_idx >= route_agent->route_length) {
            return false;
        }
        current_lane_idx = route_agent != NULL
            ? route_agent->route[cursor_idx]
            : pick_random_exit_lane(&env->rng_state, env->road_polylines, current_lane_idx, NULL, 0);
        if (current_lane_idx == -1) {
            return false;
        }
        s_on_lane = route_agent != NULL ? route_agent->route_entry_s[cursor_idx] : 0.0f;
    }
    return false;
}

static int chain_goals(
    Drive *env,
    const Agent *route_agent,
    RoutePoint cursor,
    const float *goal_spacings_meters,
    int requested_goal_count,
    GoalList *goals) {
    for (int goal_idx = 0; goal_idx < requested_goal_count; goal_idx++) {
        if (!route_point_at_distance(env, route_agent, goal_spacings_meters[goal_idx], &cursor)) {
            return goal_idx;
        }
        goals->x[goal_idx] = cursor.x;
        goals->y[goal_idx] = cursor.y;
        goals->z[goal_idx] = cursor.z;
        goals->lane[goal_idx] = cursor.lane_idx;
    }
    return requested_goal_count;
}

static void commit_goals(
    Agent *agent,
    const float *goal_x,
    const float *goal_y,
    const float *goal_z,
    const int *goal_lane,
    int valid_goal_count,
    int start_slot_idx) {
    for (int slot_idx = 0; slot_idx < NUM_GOALS; slot_idx++) {
        int source_idx = slot_idx - start_slot_idx;
        bool is_valid = source_idx >= 0 && source_idx < valid_goal_count;
        agent->list_goal_x[slot_idx] = is_valid ? goal_x[source_idx] : 0.0f;
        agent->list_goal_y[slot_idx] = is_valid ? goal_y[source_idx] : 0.0f;
        agent->list_goal_z[slot_idx] = is_valid ? goal_z[source_idx] : 0.0f;
        agent->list_goal_lane[slot_idx] = is_valid ? goal_lane[source_idx] : -1;
    }
    agent->goal_count = start_slot_idx + valid_goal_count;
    agent->current_goal_idx = start_slot_idx;
    agent->current_goal_x = agent->list_goal_x[start_slot_idx];
    agent->current_goal_y = agent->list_goal_y[start_slot_idx];
    agent->current_goal_z = agent->list_goal_z[start_slot_idx];
}

// The log-population branch of generate_new_goals_from_route
static bool generate_new_goals_from_route(Drive *env, Agent *agent) {
    if (agent->route == NULL || agent->route_length <= 0) {
        return false;
    }
    RoutePoint start = {.cursor_idx = agent->current_route_idx};
    if (start.cursor_idx < 0 || start.cursor_idx >= agent->route_length) {
        start.cursor_idx = 0;
    }
    float best_dist_sq = 1e30f;
    for (int route_idx = start.cursor_idx; route_idx < agent->route_length; route_idx++) {
        float lane_dist_sq;
        float lane_progress = compute_lane_progress(
            &env->road_polylines[agent->route[route_idx]],
            agent->sim_x,
            agent->sim_y,
            agent->cos_heading,
            agent->sin_heading,
            true,
            &lane_dist_sq);
        if (lane_dist_sq < best_dist_sq) {
            best_dist_sq = lane_dist_sq;
            start.cursor_idx = route_idx;
            start.s_on_lane = lane_progress;
        }
    }
    agent->current_route_idx = start.cursor_idx;
    float route_remaining_meters = agent->route_entry_s[start.cursor_idx] - start.s_on_lane;
    for (int route_idx = start.cursor_idx; route_idx < agent->route_length; route_idx++) {
        route_remaining_meters += agent->route_exit_s[route_idx] - agent->route_entry_s[route_idx];
    }
    float goal_radius_m = GOAL_RADIUS_M;
    if (route_remaining_meters <= goal_radius_m) {
        return false;
    }

    float goal_spacings_meters[MAX_GOALS] = {0};
    for (int goal_idx = 0; goal_idx < NUM_GOALS; goal_idx++) {
        goal_spacings_meters[goal_idx] = sample_uniform(&env->rng_state, MIN_GOAL_SPACING_M, MAX_GOAL_SPACING_M);
    }

    GoalList goals;
    int placed_goal_count = chain_goals(env, agent, start, goal_spacings_meters, NUM_GOALS, &goals);
    if (placed_goal_count == NUM_GOALS) {
        commit_goals(agent, goals.x, goals.y, goals.z, goals.lane, placed_goal_count, 0);
        return true;
    }

    int last_route_idx = agent->route_length - 1;
    RoutePoint route_exit = {.cursor_idx = last_route_idx, .s_on_lane = agent->route_exit_s[last_route_idx]};
    route_point_at_distance(env, agent, 0.0f, &route_exit);
    if (placed_goal_count == 0
        && compute_euclidean_distance(agent->sim_x, agent->sim_y, route_exit.x, route_exit.y) <= goal_radius_m
        && fabsf(agent->sim_z - route_exit.z) < Z_BUFFER) {
        return false;
    }
    goals.x[placed_goal_count] = route_exit.x;
    goals.y[placed_goal_count] = route_exit.y;
    goals.z[placed_goal_count] = route_exit.z;
    goals.lane[placed_goal_count] = route_exit.lane_idx;
    int valid_goal_count = placed_goal_count + 1;
    int start_slot_idx = NUM_GOALS - valid_goal_count;
    commit_goals(agent, goals.x, goals.y, goals.z, goals.lane, valid_goal_count, start_slot_idx);
    return true;
}

// roll_goals for a route goal source and a log population
static bool roll_goals(Drive *env, Agent *agent) {
    int last_goal_idx = agent->goal_count - 1;
    int seed_lane_idx = agent->list_goal_lane[last_goal_idx];
    if (seed_lane_idx < 0) {
        return false;
    }

    RoutePoint next = {.cursor_idx = seed_lane_idx};
    next.s_on_lane = compute_lane_progress(
        &env->road_polylines[seed_lane_idx],
        agent->list_goal_x[last_goal_idx],
        agent->list_goal_y[last_goal_idx],
        0.0f,
        0.0f,
        false,
        NULL);

    const Agent *route_agent = NULL;
    bool walk_route = agent->route != NULL;
    int reached_lane_idx = walk_route ? agent->list_goal_lane[agent->current_goal_idx - 1] : -1;
    for (int route_idx = agent->current_route_idx; walk_route && route_idx < agent->route_length; route_idx++) {
        if (agent->route[route_idx] != reached_lane_idx) {
            continue;
        }
        agent->current_route_idx = route_idx;
        break;
    }
    for (int route_idx = agent->current_route_idx; walk_route && route_agent == NULL && route_idx < agent->route_length;
         route_idx++) {
        if (agent->route[route_idx] == seed_lane_idx) {
            route_agent = agent;
            next.cursor_idx = route_idx;
        }
    }

    float spacing_meters = sample_uniform(&env->rng_state, MIN_GOAL_SPACING_M, MAX_GOAL_SPACING_M);
    if (!route_point_at_distance(env, route_agent, spacing_meters, &next)) {
        return false;
    }

    memmove(agent->list_goal_x, agent->list_goal_x + 1, last_goal_idx * sizeof(float));
    memmove(agent->list_goal_y, agent->list_goal_y + 1, last_goal_idx * sizeof(float));
    memmove(agent->list_goal_z, agent->list_goal_z + 1, last_goal_idx * sizeof(float));
    memmove(agent->list_goal_lane, agent->list_goal_lane + 1, last_goal_idx * sizeof(int));
    agent->list_goal_x[last_goal_idx] = next.x;
    agent->list_goal_y[last_goal_idx] = next.y;
    agent->list_goal_z[last_goal_idx] = next.z;
    agent->list_goal_lane[last_goal_idx] = next.lane_idx;
    agent->current_goal_idx = 0;
    agent->current_goal_x = agent->list_goal_x[0];
    agent->current_goal_y = agent->list_goal_y[0];
    agent->current_goal_z = agent->list_goal_z[0];
    return true;
}

// sim.h: traffic controls
static float stop_line_signed_side(const TrafficControlElement *tc, float x, float y) {
    float normal_x = -(tc->stop_line[4] - tc->stop_line[1]);
    float normal_y = tc->stop_line[3] - tc->stop_line[0];
    if (normal_x * cosf(tc->heading) + normal_y * sinf(tc->heading) < 0.0f) {
        normal_x = -normal_x;
        normal_y = -normal_y;
    }
    float dx = x - (tc->stop_line[0] + tc->stop_line[3]) * 0.5f;
    float dy = y - (tc->stop_line[1] + tc->stop_line[4]) * 0.5f;
    return dx * normal_x + dy * normal_y;
}

static bool agent_is_near_and_aligned_with_stop_line(Agent *agent, TrafficControlElement *tc) {
    float dx = agent->sim_x - 0.5f * (tc->stop_line[0] + tc->stop_line[3]);
    float dy = agent->sim_y - 0.5f * (tc->stop_line[1] + tc->stop_line[4]);
    if (dx * dx + dy * dy > STOP_LINE_DIST_SQ) {
        return false;
    }
    if (fabsf(agent->sim_z - 0.5f * (tc->stop_line[2] + tc->stop_line[5])) > Z_BUFFER) {
        return false;
    }
    float heading_threshold_radians = tc->type == TRAFFIC_CONTROL_TYPE_STOP_SIGN
        ? STOP_LINE_HEADING_THRESHOLD + STOP_SIGN_HEADING_TOLERANCE_RADIANS
        : STOP_LINE_HEADING_THRESHOLD;
    return fabsf(compute_heading_diff(agent->sim_heading, tc->heading)) <= heading_threshold_radians;
}

static bool agent_crossed_stop_line(Agent *agent, TrafficControlElement *tc) {
    float line_dx = tc->stop_line[3] - tc->stop_line[0];
    float line_dy = tc->stop_line[4] - tc->stop_line[1];
    float line_length = sqrtf(line_dx * line_dx + line_dy * line_dy);
    if (line_length <= 0.0f) {
        return false;
    }
    float forward_offset_m = 0.5f * agent->sim_length;

    float line_unit_x = line_dx / line_length;
    float line_unit_y = line_dy / line_length;
    float normal_x = -line_unit_y;
    float normal_y = line_unit_x;
    if (normal_x * cosf(tc->heading) + normal_y * sinf(tc->heading) < 0.0f) {
        normal_x = -normal_x;
        normal_y = -normal_y;
    }

    float midpoint_x = 0.5f * (tc->stop_line[0] + tc->stop_line[3]);
    float midpoint_y = 0.5f * (tc->stop_line[1] + tc->stop_line[4]);
    float previous_side
        = (agent->prev_x - midpoint_x) * normal_x + (agent->prev_y - midpoint_y) * normal_y + forward_offset_m;
    float current_side
        = (agent->sim_x - midpoint_x) * normal_x + (agent->sim_y - midpoint_y) * normal_y + forward_offset_m;
    if (!(previous_side < 0.0f && current_side >= 0.0f)) {
        return false;
    }

    float crossing_fraction = previous_side / (previous_side - current_side);
    float crossing_x = agent->prev_x + crossing_fraction * (agent->sim_x - agent->prev_x);
    float crossing_y = agent->prev_y + crossing_fraction * (agent->sim_y - agent->prev_y);
    float lateral_offset = (crossing_x - midpoint_x) * line_unit_x + (crossing_y - midpoint_y) * line_unit_y;
    return fabsf(lateral_offset) <= 0.5f * STOP_LINE_EXTENSION_FACTOR * line_length;
}

static bool agent_in_stop_line_lanes(const Agent *agent, const TrafficControlElement *tc) {
    float line_dx = tc->stop_line[3] - tc->stop_line[0];
    float line_dy = tc->stop_line[4] - tc->stop_line[1];
    float line_length_sq = line_dx * line_dx + line_dy * line_dy;
    if (line_length_sq <= 0.0f) {
        return false;
    }
    float rel_x = agent->sim_x - tc->stop_line[0];
    float rel_y = agent->sim_y - tc->stop_line[1];
    float along = rel_x * line_dx + rel_y * line_dy;
    float across = rel_x * line_dy - rel_y * line_dx;
    return fabsf(agent->sim_z - 0.5f * (tc->stop_line[2] + tc->stop_line[5])) <= Z_BUFFER && along >= 0.0f
        && along <= line_length_sq && across * across <= STOP_LINE_DIST_SQ * line_length_sq;
}

static void build_step_traffic_controls(Drive *env) {
    int red_count = 0;
    int stop_count = 0;
    for (int i = 0; i < env->num_traffic_elements; i++) {
        const TrafficControlElement *tc = &env->traffic_elements[i];
        if (tc->type == TRAFFIC_CONTROL_TYPE_TRAFFIC_LIGHT && tc->num_controlled_lanes > 0 && tc->states != NULL
            && env->timestep < tc->state_size && tc->states[env->timestep] == TRAFFIC_CONTROL_STATE_RED) {
            env->active_red_tc_x[red_count] = 0.5f * (tc->stop_line[0] + tc->stop_line[3]);
            env->active_red_tc_y[red_count] = 0.5f * (tc->stop_line[1] + tc->stop_line[4]);
            env->active_red_tc_idx[red_count] = i;
            red_count++;
        } else if (tc->type == TRAFFIC_CONTROL_TYPE_STOP_SIGN) {
            env->active_stop_sign_x[stop_count] = 0.5f * (tc->stop_line[0] + tc->stop_line[3]);
            env->active_stop_sign_y[stop_count] = 0.5f * (tc->stop_line[1] + tc->stop_line[4]);
            env->active_stop_sign_idx[stop_count] = i;
            stop_count++;
        }
    }
    env->active_red_tc_count = red_count;
    env->active_stop_sign_count = stop_count;
}

static inline bool tc_within_stop_line_dist(const Agent *agent, float tc_x, float tc_y) {
    float dx = agent->sim_x - tc_x;
    float dy = agent->sim_y - tc_y;
    return dx * dx + dy * dy <= STOP_LINE_DIST_SQ;
}

// Eval mode, no yellow: the step's red list, no front margin
static bool check_red_light_violation(Drive *env, Agent *agent) {
    float front_offset_m = 0.5f * agent->sim_length + 0.0f;
    float rear_offset_m = 0.5f * agent->sim_length + RED_LIGHT_TAIL_CLEARANCE_M;
    float front_x = agent->sim_x + front_offset_m * agent->cos_heading;
    float front_y = agent->sim_y + front_offset_m * agent->sin_heading;
    float rear_x = agent->sim_x - rear_offset_m * agent->cos_heading;
    float rear_y = agent->sim_y - rear_offset_m * agent->sin_heading;
    float prev_front_x = agent->prev_x + front_offset_m * agent->prev_cos_heading;
    float prev_front_y = agent->prev_y + front_offset_m * agent->prev_sin_heading;

    for (int k = 0; k < env->active_red_tc_count; k++) {
        int i = env->active_red_tc_idx[k];
        TrafficControlElement *tc = &env->traffic_elements[i];
        float midpoint_x = env->active_red_tc_x[k];
        float midpoint_y = env->active_red_tc_y[k];
        float dx = agent->sim_x - midpoint_x;
        float dy = agent->sim_y - midpoint_y;
        if (dx * dx + dy * dy > RED_LIGHT_DIST_SQ) {
            continue;
        }
        if (fabsf(agent->sim_z - 0.5f * (tc->stop_line[2] + tc->stop_line[5])) > Z_BUFFER
            || fabsf(compute_heading_diff(agent->sim_heading, tc->heading)) > STOP_LINE_HEADING_THRESHOLD) {
            continue;
        }

        float front_side = stop_line_signed_side(tc, front_x, front_y);
        if (front_side < 0.0f) {
            continue;
        }
        float rear_side = stop_line_signed_side(tc, rear_x, rear_y);
        bool tunneled = rear_side >= 0.0f;
        float span_start_x = tunneled ? prev_front_x : rear_x;
        float span_start_y = tunneled ? prev_front_y : rear_y;
        float span_start_side = tunneled ? stop_line_signed_side(tc, prev_front_x, prev_front_y) : rear_side;
        if (span_start_side >= 0.0f) {
            continue;
        }

        float line_dx = tc->stop_line[3] - tc->stop_line[0];
        float line_dy = tc->stop_line[4] - tc->stop_line[1];
        float line_length = sqrtf(line_dx * line_dx + line_dy * line_dy);
        float crossing_fraction = span_start_side / (span_start_side - front_side);
        float crossing_x = span_start_x + crossing_fraction * (front_x - span_start_x);
        float crossing_y = span_start_y + crossing_fraction * (front_y - span_start_y);
        float lateral_offset_m
            = ((crossing_x - midpoint_x) * line_dx + (crossing_y - midpoint_y) * line_dy) / line_length;
        if (fabsf(lateral_offset_m) > 0.5f * line_length + RED_LIGHT_LATERAL_EXTENSION_M) {
            continue;
        }

        bool in_own_lanes = agent_in_stop_line_lanes(agent, tc);
        bool yields = false;
        for (int j = 0; j < env->num_traffic_elements && !yields; j++) {
            TrafficControlElement *other = &env->traffic_elements[j];
            yields = j != i && other->type == TRAFFIC_CONTROL_TYPE_TRAFFIC_LIGHT
                && (!in_own_lanes
                    || (other->num_controlled_lanes > 0 && env->timestep < other->state_size
                        && (other->states[env->timestep] == 3 /* GREEN */
                            || other->states[env->timestep] == 2 /* YELLOW */)))
                && fabsf(compute_heading_diff(other->heading, tc->heading)) <= STOP_LINE_HEADING_THRESHOLD
                && agent_in_stop_line_lanes(agent, other);
        }
        if (!yields) {
            return true;
        }
    }
    return false;
}

static bool agent_in_stop_sign_trigger_box(Agent *agent, TrafficControlElement *tc) {
    float line_dx = tc->stop_line[3] - tc->stop_line[0];
    float line_dy = tc->stop_line[4] - tc->stop_line[1];
    float line_length = sqrtf(line_dx * line_dx + line_dy * line_dy);
    float normal_x = -line_dy / line_length;
    float normal_y = line_dx / line_length;
    if (normal_x * cosf(tc->heading) + normal_y * sinf(tc->heading) < 0.0f) {
        normal_x = -normal_x;
        normal_y = -normal_y;
    }

    Agent trigger_box = {0};
    trigger_box.sim_x = 0.5f * (tc->stop_line[0] + tc->stop_line[3]) - 0.5f * STOP_SIGN_TRIGGER_DEPTH_M * normal_x;
    trigger_box.sim_y = 0.5f * (tc->stop_line[1] + tc->stop_line[4]) - 0.5f * STOP_SIGN_TRIGGER_DEPTH_M * normal_y;
    trigger_box.sim_z = agent->sim_z;
    trigger_box.sim_height = agent->sim_height;
    trigger_box.cos_heading = normal_x;
    trigger_box.sin_heading = normal_y;
    trigger_box.sim_length = STOP_SIGN_TRIGGER_DEPTH_M;
    trigger_box.sim_width = line_length;
    return check_obb_collision(agent, &trigger_box);
}

static bool check_stop_sign_violation(Drive *env, Agent *agent) {
    bool is_stopped = agent->sim_speed <= AGENT_STOPPED_SPEED_THRESHOLD;
    bool stopped_sign_near = false;
    bool violated = false;
    int new_stopped_idx = -1;
    for (int k = 0; k < env->active_stop_sign_count; k++) {
        if (!tc_within_stop_line_dist(agent, env->active_stop_sign_x[k], env->active_stop_sign_y[k])) {
            continue;
        }
        int i = env->active_stop_sign_idx[k];
        TrafficControlElement *tc = &env->traffic_elements[i];
        if (!agent_is_near_and_aligned_with_stop_line(agent, tc)) {
            continue;
        }
        if (agent_crossed_stop_line(agent, tc)) {
            violated = violated || agent->stop_sign_stopped_idx != i;
            continue;
        }
        stopped_sign_near = stopped_sign_near || agent->stop_sign_stopped_idx == i;
        if (is_stopped && agent_in_stop_sign_trigger_box(agent, tc)) {
            new_stopped_idx = i;
        }
    }
    agent->stop_sign_stopped_idx = new_stopped_idx != -1 ? new_stopped_idx
        : stopped_sign_near                              ? agent->stop_sign_stopped_idx
                                                         : -1;
    return violated;
}

// sim.h: collisions
static bool check_moving_obb_collision(Agent *a, Agent *b, float a_disp, float b_disp) {
    float a_top = a->sim_z + a->sim_height;
    float b_top = b->sim_z + b->sim_height;
    if (a_top < b->sim_z || b_top < a->sim_z) {
        return false;
    }
    if (check_obb_collision(a, b)) {
        return true;
    }
    if (a_disp < COLLISION_SKIP_DISP_M && b_disp < COLLISION_SKIP_DISP_M) {
        return false;
    }
    Agent *pair[2] = {a, b};
    float corners_prev[2][4][2], corners_cur[2][4][2];
    for (int d = 0; d < 2; d++) {
        compute_agent_corners(pair[d], true, corners_prev[d]);
        compute_agent_corners(pair[d], false, corners_cur[d]);
    }
    for (int step = 0; step < 2 * 4; step++) {
        int d = step / 4;
        int k = step % 4;
        Agent *ego = pair[1 - d];
        float q_prev[2], q_cur[2];
        project_point_to_prev_ego_frame(ego, corners_prev[d][k][0], corners_prev[d][k][1], q_prev);
        project_point_to_ego_frame(ego, corners_cur[d][k][0], corners_cur[d][k][1], &q_cur[0], &q_cur[1]);
        if (check_segment_intersects_aabb(q_prev, q_cur, ego->sim_length / 2.0f, ego->sim_width / 2.0f)) {
            return true;
        }
    }
    return false;
}

// collision_check without the step's broadphase, as a replayed agent entering mid-step runs it
static int collision_check(Drive *env, Agent *agent, int start_idx) {
    if (!is_agent_in_scene(agent)) {
        return -1;
    }
    float ego_disp = compute_euclidean_distance(agent->sim_x, agent->sim_y, agent->prev_x, agent->prev_y);
    for (int i = start_idx; i < env->num_total_agents; i++) {
        Agent *other_agent = &env->agents[i];
        if (agent == other_agent || !is_agent_in_scene(other_agent)) {
            continue;
        }
        float other_disp = compute_euclidean_distance(
            other_agent->sim_x,
            other_agent->sim_y,
            other_agent->prev_x,
            other_agent->prev_y);
        float threshold = agent->radius + other_agent->radius + COLLISION_PAIR_MARGIN_M + ego_disp + other_disp;
        float ddx = other_agent->sim_x - agent->sim_x;
        float ddy = other_agent->sim_y - agent->sim_y;
        if (ddx * ddx + ddy * ddy > threshold * threshold) {
            continue;
        }
        if (check_moving_obb_collision(agent, other_agent, ego_disp, other_disp)) {
            return i;
        }
    }
    return -1;
}

// collision_check_broadphase's circle test, for the metrics pass; any collider flags the agent
static bool collides_in_metrics_pass(Drive *env, Agent *agent) {
    if (!is_agent_in_scene(agent)) {
        return false;
    }
    float ego_disp = compute_euclidean_distance(agent->sim_x, agent->sim_y, agent->prev_x, agent->prev_y);
    const float ego_base = agent->radius + ego_disp + COLLISION_PAIR_MARGIN_M + COLLISION_CIRCLE_SLACK_M;
    for (int i = 0; i < env->num_total_agents; i++) {
        Agent *other_agent = &env->agents[i];
        if (other_agent == agent || !is_agent_in_scene(other_agent)) {
            continue;
        }
        float other_disp = compute_euclidean_distance(
            other_agent->sim_x,
            other_agent->sim_y,
            other_agent->prev_x,
            other_agent->prev_y);
        float reach = other_agent->radius + other_disp;
        float ddx = other_agent->sim_x - agent->sim_x;
        float ddy = other_agent->sim_y - agent->sim_y;
        float threshold = ego_base + reach;
        if (ddx * ddx + ddy * ddy > threshold * threshold) {
            continue;
        }
        if (check_moving_obb_collision(agent, other_agent, ego_disp, other_disp)) {
            return true;
        }
    }
    return false;
}

// sim.h: metrics
static inline void scan_metrics_cell_edges(
    Agent *agent,
    const GridMap *grid_map,
    int start,
    int end,
    bool check_z,
    const MovingBoxAabb *aabb,
    bool *is_offroad) {
    const float az = agent->sim_z;
    for (int i = start; i < end; i++) {
        if (check_z && fabsf(grid_map->cell_edge_z0[i] - az) > Z_BUFFER) {
            continue;
        }
        const GridRoadEdge *edge = &grid_map->cell_edges[i];
        if (segment_may_hit_moving_box_aabb(edge->x0, edge->y0, edge->x1, edge->y1, aabb)
            && check_segment_crosses_moving_box(edge->x0, edge->y0, edge->x1, edge->y1, agent)) {
            *is_offroad = true;
            return;
        }
    }
}

static inline bool edge_aabb_overlaps(const GridCellMetrics *cm, const MovingBoxAabb *aabb) {
    const float *ea = cm->edge_aabb;
    return ea[1] >= aabb->min_x && ea[0] <= aabb->max_x && ea[3] >= aabb->min_y && ea[2] <= aabb->max_y;
}

// The road-edge half of scan_metrics_5x5_center_first and scan_metrics_outer_ring
static bool scan_offroad_edges(Agent *agent, const GridMap *grid_map, int grid_idx, bool check_z) {
    const int cols = grid_map->grid_cols;
    const int rows = grid_map->grid_rows;
    const int cell_x = grid_idx % cols;
    const int cell_y = grid_idx / cols;
    const GridCellMetrics *center_cm = &grid_map->cell_metrics[grid_idx];
    const int cell_step[9] = {0, -cols - 1, -cols, -cols + 1, -1, 1, cols - 1, cols, cols + 1};
    MovingBoxAabb aabb = compute_moving_box_aabb(agent);
    bool is_offroad = false;
    for (int k = 0; k < 9; k++) {
        if (is_offroad || (center_cm->inner_edge_mask & (1u << k)) == 0u) {
            continue;
        }
        const GridCellMetrics *cm = &grid_map->cell_metrics[grid_idx + cell_step[k]];
        if (edge_aabb_overlaps(cm, &aabb)) {
            scan_metrics_cell_edges(agent, grid_map, cm->edge_start, cm->edge_end, check_z, &aabb, &is_offroad);
        }
    }
    float edge_reach = fast_maxf(
        fast_maxf(aabb.max_x - agent->sim_x, agent->sim_x - aabb.min_x),
        fast_maxf(aabb.max_y - agent->sim_y, agent->sim_y - aabb.min_y));
    if (is_offroad || edge_reach < center_cm->outer_edge_margin) {
        return is_offroad;
    }
    for (int k = 9; k < 25; k++) {
        int nx = cell_x + METRICS_5X5_OFFSETS[k][0];
        int ny = cell_y + METRICS_5X5_OFFSETS[k][1];
        if ((unsigned int) nx >= (unsigned int) cols || (unsigned int) ny >= (unsigned int) rows) {
            continue;
        }
        const GridCellMetrics *cm = &grid_map->cell_metrics[ny * cols + nx];
        if (!is_offroad && edge_aabb_overlaps(cm, &aabb)) {
            scan_metrics_cell_edges(agent, grid_map, cm->edge_start, cm->edge_end, check_z, &aabb, &is_offroad);
        }
    }
    return is_offroad;
}

// compute_metrics up to the goal check; behaviors are "ignore", so an infraction only ends the agent's step
static void compute_metrics(Drive *env, int agent_idx) {
    Agent *agent = &env->agents[agent_idx];
    memset(agent->metrics_array, 0, sizeof(agent->metrics_array));
    int grid_idx = get_grid_index(env, agent->sim_x, agent->sim_y);
    if (grid_idx == -1) {
        agent->metrics_array[OFFROAD_IDX] = 1.0f;
        return;
    }
    const GridMap *grid_map = &env->grid_map;
    bool check_z = grid_map->has_nonzero_z || agent->sim_z != 0.0f;
    bool has_entities_5x5 = (grid_map->cell_metrics[grid_idx].flags & CELL_FLAG_HAS_5X5_ENTITIES) != 0u;
    bool is_offroad = !has_entities_5x5 || scan_offroad_edges(agent, grid_map, grid_idx, check_z);
    if (is_offroad) {
        agent->metrics_array[OFFROAD_IDX] = 1.0f;
        return;
    }
    if (collides_in_metrics_pass(env, agent)) {
        agent->metrics_array[COLLISION_IDX] = 1.0f;
        return;
    }
    if (check_red_light_violation(env, agent)) {
        agent->metrics_array[RED_LIGHT_IDX] = 1.0f;
        return;
    }
    if (check_stop_sign_violation(env, agent)) {
        agent->metrics_array[STOP_SIGN_IDX] = 1.0f;
        return;
    }

    float goal_radius = GOAL_RADIUS_M;
    float goal_bound = goal_radius + 1e-4f;
    float goal_dist_sq = compute_point_to_segment_distance_sq(
        agent->current_goal_x,
        agent->current_goal_y,
        agent->prev_x,
        agent->prev_y,
        agent->sim_x,
        agent->sim_y);
    float goal_z_dist = fabsf(agent->sim_z - agent->current_goal_z);
    if (agent->current_goal_idx < agent->goal_count && goal_dist_sq < goal_bound * goal_bound && goal_z_dist < Z_BUFFER
        && sqrtf(goal_dist_sq) < goal_radius) {
        agent->metrics_array[REACHED_GOAL_IDX] = 1.0f;
        agent->current_goal_idx++;
        if (agent->current_goal_idx < agent->goal_count) {
            agent->current_goal_x = agent->list_goal_x[agent->current_goal_idx];
            agent->current_goal_y = agent->list_goal_y[agent->current_goal_idx];
            agent->current_goal_z = agent->list_goal_z[agent->current_goal_idx];
        }
    }
}

// sim.h: log replay
static void load_pose_from_log(Agent *agent, int step, bool loads_box) {
    agent->sim_x = agent->log_trajectory_x[step];
    agent->sim_y = agent->log_trajectory_y[step];
    agent->sim_z = agent->log_trajectory_z[step];
    agent->sim_heading = agent->log_heading[step];
    agent->cos_heading = cosf(agent->sim_heading);
    agent->sin_heading = sinf(agent->sim_heading);
    if (loads_box) {
        agent->sim_length = agent->log_length[step];
        agent->sim_width = agent->log_width[step];
        agent->sim_height = agent->log_height[step];
        update_agent_box_geometry(agent);
    }
    copy_pose_to_prev(agent);
    agent->sim_vx = agent->log_velocity_x[step];
    agent->sim_vy = agent->log_velocity_y[step];
    update_agent_speed(agent);
}

static void move_expert(Drive *env, int agent_idx) {
    Agent *agent = &env->agents[agent_idx];
    int t = env->timestep;
    if (t < 0 || t >= agent->trajectory_size || agent->log_valid[t] == 0) {
        agent->sim_status = AGENT_SIM_STATUS_ABSENT;
        return;
    }
    bool is_entering = agent->sim_status == AGENT_SIM_STATUS_ABSENT;
    load_pose_from_log(agent, t, true);
    agent->sim_status = AGENT_SIM_STATUS_ACTIVE;
    if (t > 0 && agent->log_valid[t - 1] != 0) {
        agent->prev_x = agent->log_trajectory_x[t - 1];
        agent->prev_y = agent->log_trajectory_y[t - 1];
        agent->prev_cos_heading = cosf(agent->log_heading[t - 1]);
        agent->prev_sin_heading = sinf(agent->log_heading[t - 1]);
    }
    bool may_enter = agent_idx == env->ego_agent_idx || env->late_entry_open;
    if (is_entering && (!may_enter || collision_check(env, agent, 0) != -1)) {
        agent->sim_status = AGENT_SIM_STATUS_ABSENT;
    }
}

static void move_agent(Drive *env, int agent_idx) {
    Agent *agent = &env->agents[agent_idx];
    bool is_log_revivable = agent->sim_status == AGENT_SIM_STATUS_ABSENT;
    if (agent->sim_status != AGENT_SIM_STATUS_ACTIVE && !is_log_revivable) {
        copy_pose_to_prev(agent);
        return;
    }
    move_expert(env, agent_idx);
}

static bool ego_follows_log(const Drive *env) {
    const Agent *ego = &env->agents[env->ego_agent_idx];
    int t = env->timestep - 1;
    if (t >= ego->trajectory_size || !ego->log_valid[t]) {
        return false;
    }
    float dx = ego->sim_x - ego->log_trajectory_x[t];
    float dy = ego->sim_y - ego->log_trajectory_y[t];
    float heading_error_rad = fabsf(remainderf(ego->sim_heading - ego->log_heading[t], TWO_PI));
    return dx * dx + dy * dy <= LATE_ENTRY_EGO_MAX_OFFSET_METERS * LATE_ENTRY_EGO_MAX_OFFSET_METERS
        && heading_error_rad <= LATE_ENTRY_EGO_MAX_HEADING_ERROR_RAD;
}

// map_io.h: the sections the audit reads
typedef struct MapReader {
    const unsigned char *data;
    size_t size;
    size_t offset;
    int failed;
} MapReader;

typedef struct MapSection {
    MapReader reader;
    int count;
    int frames;
    int present;
} MapSection;

enum { MAP_SECTION_AGENTS, MAP_SECTION_POLYLINES, MAP_SECTION_TRAFFIC, MAP_SECTION_METADATA, MAP_SECTION_COUNT };
static const char MAP_SECTION_TAGS[MAP_SECTION_COUNT][MAP_TAG_BYTES + 1] = {"AGENTS", "ROADPOLY", "TRAFFIC", "METADATA"};

static void read_values(MapReader *reader, void *values, size_t value_size, size_t count) {
    if (reader->failed || count > (reader->size - reader->offset) / value_size) {
        reader->failed = 1;
        return;
    }
    if (count) {
        memcpy(values, reader->data + reader->offset, value_size * count);
    }
    reader->offset += value_size * count;
}

static int read_int(MapReader *reader) {
    int32_t value = 0;
    read_values(reader, &value, sizeof(value), 1);
    return value;
}

static float read_float(MapReader *reader) {
    float value = 0.0f;
    read_values(reader, &value, sizeof(value), 1);
    reader->failed |= !isfinite(value);
    return value;
}

static int read_count(MapReader *reader, size_t item_bytes) {
    int count = read_int(reader);
    if (count < 0 || (size_t) count > (reader->size - reader->offset) / item_bytes) {
        reader->failed = 1;
    }
    return reader->failed ? 0 : count;
}

static void *read_array(MapReader *reader, size_t value_size, size_t count) {
    if (reader->failed || count == 0) {
        return NULL;
    }
    if (count > (reader->size - reader->offset) / value_size) {
        reader->failed = 1;
        return NULL;
    }
    void *values = malloc(value_size * count);
    if (values == NULL) {
        reader->failed = 1;
        return NULL;
    }
    read_values(reader, values, value_size, count);
    return values;
}

static float *read_float_array(MapReader *reader, size_t count) {
    float *values = read_array(reader, sizeof(float), count);
    for (size_t index = 0; values != NULL && index < count; index++) {
        reader->failed |= !isfinite(values[index]);
    }
    return values;
}

static void read_map_padding(MapReader *reader, size_t alignment) {
    size_t padding = (alignment - reader->offset % alignment) % alignment;
    unsigned char values[MAP_ALIGNMENT] = {0};
    read_values(reader, values, 1, padding);
    for (size_t index = 0; index < padding; index++) {
        reader->failed |= values[index] != 0;
    }
}

static void skip_map_string(MapReader *reader) {
    int length = read_count(reader, 1);
    reader->offset += reader->failed ? 0 : (size_t) length;
    read_map_padding(reader, sizeof(int32_t));
}

static int read_map_directory(MapReader *reader, MapSection sections[MAP_SECTION_COUNT]) {
    char magic[MAP_TAG_BYTES] = {0};
    read_values(reader, magic, 1, sizeof(magic));
    uint16_t version[2] = {0};
    read_values(reader, version, sizeof(uint16_t), 2);
    int count = read_count(reader, MAP_DIRECTORY_ENTRY_BYTES);
    if (reader->failed || memcmp(magic, MAP_MAGIC, sizeof(magic)) != 0 || version[0] != 0 || version[1] != 4) {
        return -1;
    }
    for (int index = 0; index < count; index++) {
        char tag[MAP_TAG_BYTES] = {0};
        read_values(reader, tag, 1, sizeof(tag));
        uint64_t span[2] = {0};
        read_values(reader, span, sizeof(uint64_t), 2);
        int records = read_int(reader);
        int frames = read_int(reader);
        if (reader->failed || span[0] % MAP_ALIGNMENT || span[0] > reader->size || span[1] > reader->size - span[0]
            || records < 0 || frames < 0) {
            return -1;
        }
        for (int section_idx = 0; section_idx < MAP_SECTION_COUNT; section_idx++) {
            if (memcmp(tag, MAP_SECTION_TAGS[section_idx], sizeof(tag)) == 0) {
                sections[section_idx] = (MapSection) {
                    .reader = {.data = reader->data + span[0], .size = span[1]},
                    .count = records,
                    .frames = frames,
                    .present = 1,
                };
            }
        }
    }
    for (int section_idx = 0; section_idx < MAP_SECTION_COUNT; section_idx++) {
        if (!sections[section_idx].present) {
            return -1;
        }
    }
    return 0;
}

static MapReader read_map_record(const MapSection *section, int index) {
    MapReader table = section->reader;
    uint64_t table_size = ((uint64_t) section->count + 1) * sizeof(uint64_t);
    table.offset = (size_t) index * sizeof(uint64_t);
    uint64_t bounds[2] = {0};
    read_values(&table, bounds, sizeof(uint64_t), 2);
    if (table.failed || bounds[0] < table_size || bounds[1] < bounds[0] || bounds[1] > table.size
        || bounds[0] % MAP_ALIGNMENT || bounds[1] % MAP_ALIGNMENT) {
        return (MapReader) {.failed = 1};
    }
    return (MapReader) {.data = table.data + bounds[0], .size = bounds[1] - bounds[0]};
}

static int finish_map_record(MapReader *reader) {
    read_map_padding(reader, MAP_ALIGNMENT);
    return reader->failed || reader->offset != reader->size ? -1 : 0;
}

static int read_trajectory(MapReader *reader, int frames, int expected_frames, float **channels[], int **valid) {
    int first = read_int(reader);
    int stored = read_int(reader);
    int flags = read_int(reader);
    int frame_count = flags & MAP_TRACK_FRAME_OVERRIDE ? read_int(reader) : frames;
    if (reader->failed || flags < 0 || flags > 31 || first < 0 || stored < 0 || frame_count != expected_frames
        || first > frame_count || stored > frame_count - first) {
        reader->failed = 1;
        return 0;
    }
    for (int channel = 0; channel < MAP_TRACK_FLOAT_CHANNELS; channel++) {
        *channels[channel] = calloc(frame_count ? frame_count : 1, sizeof(float));
        if (*channels[channel] == NULL) {
            reader->failed = 1;
            return 0;
        }
        if (channel == MAP_TRACK_Z_CHANNEL && (flags & MAP_TRACK_ZERO_Z)) {
            continue;
        }
        int scalar = channel >= MAP_TRACK_LENGTH_CHANNEL
            && (flags & (MAP_TRACK_CONSTANT_LENGTH << (channel - MAP_TRACK_LENGTH_CHANNEL)));
        float constant = scalar ? read_float(reader) : 0.0f;
        if (!scalar) {
            read_values(reader, *channels[channel] + first, sizeof(float), stored);
        }
        for (int step = first; step < first + stored && !reader->failed; step++) {
            (*channels[channel])[step] = scalar ? constant : (*channels[channel])[step];
        }
    }
    *valid = calloc(frame_count ? frame_count : 1, sizeof(int));
    if (*valid == NULL) {
        reader->failed = 1;
        return 0;
    }
    for (int step = first; step < first + stored && !reader->failed; step++) {
        unsigned char value = 0;
        read_values(reader, &value, 1, 1);
        (*valid)[step] = value;
    }
    read_map_padding(reader, sizeof(int32_t));
    return frame_count;
}

static int read_map_agents(const MapSection *section, Drive *drive) {
    drive->agents = calloc(section->count ? section->count : 1, sizeof(Agent));
    if (drive->agents == NULL) {
        return -1;
    }
    drive->num_total_agents = section->count;
    for (int index = 0; index < section->count; index++) {
        MapReader reader = read_map_record(section, index);
        Agent *agent = &drive->agents[index];
        agent->id = read_int(&reader);
        agent->type = read_int(&reader);
        float **channels[MAP_TRACK_FLOAT_CHANNELS]
            = {&agent->log_trajectory_x,
               &agent->log_trajectory_y,
               &agent->log_trajectory_z,
               &agent->log_heading,
               &agent->log_velocity_x,
               &agent->log_velocity_y,
               &agent->log_length,
               &agent->log_width,
               &agent->log_height};
        agent->trajectory_size
            = read_trajectory(&reader, section->frames, drive->log_length, channels, &agent->log_valid);
        agent->route_length = read_count(&reader, sizeof(int));
        agent->route = read_array(&reader, sizeof(int), agent->route_length);
        agent->route_entry_s = read_float_array(&reader, agent->route_length);
        agent->route_exit_s = read_float_array(&reader, agent->route_length);
        if (finish_map_record(&reader) != 0 || agent->id < 0 || (agent->id == EGO_IDX) != (index == 0)
            || agent->type < UNKNOWN || agent->type > CYCLIST) {
            return -1;
        }
    }
    return 0;
}

static int read_map_roads(const MapSection *section, Drive *drive) {
    drive->road_polylines = calloc(section->count ? section->count : 1, sizeof(RoadPolyline));
    if (drive->road_polylines == NULL) {
        return -1;
    }
    drive->num_road_polylines = section->count;
    for (int index = 0; index < section->count; index++) {
        MapReader reader = read_map_record(section, index);
        RoadPolyline *road = &drive->road_polylines[index];
        road->id = read_int(&reader);
        road->layer = read_int(&reader);
        road->type = read_int(&reader);
        int points = read_int(&reader);
        int flags = read_int(&reader);
        if (reader.failed || flags < 0 || flags > MAP_ROAD_ZERO_Z || points < 2
            || (size_t) points > (reader.size - reader.offset) / (sizeof(float) * (4 - flags))) {
            return -1;
        }
        road->x = read_float_array(&reader, points);
        road->y = read_float_array(&reader, points);
        road->z = flags ? calloc(points, sizeof(float)) : read_float_array(&reader, points);
        road->segment_size = points;
        reader.offset += sizeof(float) * (size_t) points; // Headings: the audit reads no lane heading
        if (reader.failed || road->z == NULL) {
            return -1;
        }
        if (is_road_lane(road->layer)) {
            for (int list = 0; list < 4; list++) {
                int count = read_count(&reader, sizeof(int));
                int *values = read_array(&reader, sizeof(int), count);
                if (list == 1) {
                    road->num_exits = count;
                    road->exit_lanes = values;
                } else {
                    free(values);
                }
            }
            read_float(&reader); // Speed limit
            road->cum_lengths = read_float_array(&reader, points);
            free(read_float_array(&reader, points)); // Curvatures
            road->length = road->cum_lengths != NULL ? road->cum_lengths[points - 1] : 0.0f;
        }
        if (finish_map_record(&reader) != 0) {
            return -1;
        }
    }
    return 0;
}

static int read_map_traffic(const MapSection *section, Drive *drive) {
    drive->traffic_elements = calloc(section->count ? section->count : 1, sizeof(TrafficControlElement));
    if (drive->traffic_elements == NULL) {
        return -1;
    }
    drive->num_traffic_elements = section->count;
    for (int index = 0; index < section->count; index++) {
        MapReader reader = read_map_record(section, index);
        TrafficControlElement *control = &drive->traffic_elements[index];
        read_int(&reader); // Id
        control->type = read_int(&reader);
        for (int point = 0; point < MAP_STOP_LINE_FLOATS; point++) {
            control->stop_line[point] = read_float(&reader);
        }
        control->heading = read_float(&reader);
        control->state_size = read_count(&reader, sizeof(int));
        control->states = read_array(&reader, sizeof(int), control->state_size);
        control->num_controlled_lanes = read_count(&reader, sizeof(int));
        control->controlled_lanes = read_array(&reader, sizeof(int), control->num_controlled_lanes);
        if (finish_map_record(&reader) != 0 || (control->state_size && control->state_size != drive->log_length)) {
            return -1;
        }
    }
    return 0;
}

static int read_map_metadata(const MapSection *section, Drive *drive) {
    MapReader reader = section->reader;
    for (int index = 0; index < 3; index++) {
        skip_map_string(&reader); // Scenario id, dataset, location
    }
    drive->log_length = read_int(&reader);
    drive->log_dt = read_float(&reader);
    return reader.failed || drive->log_length < 0 || drive->log_dt < 0 || (drive->log_length && drive->log_dt == 0)
        ? -1
        : 0;
}

static int find_road_idx(const Drive *drive, int id) {
    for (int index = 0; index < drive->num_road_polylines; index++) {
        if (drive->road_polylines[index].id == id) {
            return is_road_lane(drive->road_polylines[index].layer) ? index : -1;
        }
    }
    return -1;
}

static int resolve_lane_refs(const Drive *drive, int *lane_ids, int count) {
    for (int index = 0; index < count; index++) {
        lane_ids[index] = find_road_idx(drive, lane_ids[index]);
        if (lane_ids[index] < 0) {
            return -1;
        }
    }
    return 0;
}

// resolve_map_refs, validate_route_spans and subsample_log_frames for the fields the audit reads
static int resolve_map_refs(Drive *drive) {
    for (int index = 0; index < drive->num_total_agents; index++) {
        Agent *agent = &drive->agents[index];
        if (resolve_lane_refs(drive, agent->route, agent->route_length) != 0) {
            return -1;
        }
        for (int route_idx = 0; route_idx < agent->route_length; route_idx++) {
            float entry_s = agent->route_entry_s[route_idx];
            float exit_s = agent->route_exit_s[route_idx];
            float lane_length = drive->road_polylines[agent->route[route_idx]].length;
            if (entry_s < -MAP_ROUTE_SPAN_TOLERANCE_METERS || entry_s > exit_s + MAP_ROUTE_SPAN_TOLERANCE_METERS
                || exit_s > lane_length + MAP_ROUTE_SPAN_TOLERANCE_METERS) {
                return -1;
            }
            agent->route_entry_s[route_idx] = fminf(fmaxf(entry_s, 0.0f), lane_length);
            agent->route_exit_s[route_idx] = fminf(fmaxf(exit_s, agent->route_entry_s[route_idx]), lane_length);
        }
    }
    for (int index = 0; index < drive->num_road_polylines; index++) {
        RoadPolyline *road = &drive->road_polylines[index];
        if (resolve_lane_refs(drive, road->exit_lanes, road->num_exits) != 0) {
            return -1;
        }
    }
    for (int index = 0; index < drive->num_traffic_elements; index++) {
        TrafficControlElement *control = &drive->traffic_elements[index];
        if (resolve_lane_refs(drive, control->controlled_lanes, control->num_controlled_lanes) != 0) {
            return -1;
        }
    }
    return 0;
}

static int subsample_log_frames(Drive *drive) {
    if (drive->log_length == 0) {
        return 0;
    }
    int stride = (int) roundf(ENV_DT / drive->log_dt);
    if (stride < 1 || fabsf((float) stride * drive->log_dt - ENV_DT) > LOG_DT_TOLERANCE_SECONDS) {
        return -1;
    }
    if (stride == 1) {
        return 0;
    }
    int frame_count = (drive->log_length + stride - 1) / stride;
    for (int index = 0; index < drive->num_total_agents; index++) {
        Agent *agent = &drive->agents[index];
        float *channels[MAP_TRACK_FLOAT_CHANNELS]
            = {agent->log_trajectory_x,
               agent->log_trajectory_y,
               agent->log_trajectory_z,
               agent->log_heading,
               agent->log_velocity_x,
               agent->log_velocity_y,
               agent->log_length,
               agent->log_width,
               agent->log_height};
        for (int step = 1; step < frame_count; step++) {
            for (int channel = 0; channel < MAP_TRACK_FLOAT_CHANNELS; channel++) {
                channels[channel][step] = channels[channel][step * stride];
            }
            agent->log_valid[step] = agent->log_valid[step * stride];
        }
        agent->trajectory_size = frame_count;
    }
    for (int index = 0; index < drive->num_traffic_elements; index++) {
        TrafficControlElement *control = &drive->traffic_elements[index];
        for (int step = 1; step < control->state_size && step < frame_count; step++) {
            control->states[step] = control->states[step * stride];
        }
        control->state_size = control->state_size ? frame_count : 0;
    }
    drive->log_length = frame_count;
    drive->log_dt = ENV_DT;
    return 0;
}

static int load_map_binary(const unsigned char *data, size_t size, Drive *drive) {
    MapReader reader = {.data = data, .size = size};
    MapSection sections[MAP_SECTION_COUNT] = {0};
    bool invalid = read_map_directory(&reader, sections) != 0
        || read_map_metadata(&sections[MAP_SECTION_METADATA], drive) != 0
        || read_map_agents(&sections[MAP_SECTION_AGENTS], drive) != 0
        || read_map_roads(&sections[MAP_SECTION_POLYLINES], drive) != 0
        || read_map_traffic(&sections[MAP_SECTION_TRAFFIC], drive) != 0 || resolve_map_refs(drive) != 0
        || subsample_log_frames(drive) != 0;
    return invalid ? -1 : 0;
}

// sim.h: assign_agent_groups and populate_agents with every controller on replay and controllable agents scored
static bool is_controllable(const Agent *agent) {
    return agent->type == VEHICLE && agent->log_valid[INIT_STEP] && agent->route_length != 0;
}

static int populate_agents(Drive *env) {
    if (env->num_total_agents == 0 || !env->agents[0].log_valid[INIT_STEP]) {
        return -1; // The ego cannot replay from the first step: Macadam skips the scene
    }
    Agent *compacted = calloc(env->num_total_agents, sizeof(Agent));
    if (compacted == NULL) {
        return -1;
    }
    int num_scored = 0;
    for (int i = 0; i < env->num_total_agents; i++) {
        num_scored += is_controllable(&env->agents[i]) && num_scored < MAX_AGENTS;
    }
    int scored_pos = 0;
    int background_pos = num_scored;
    for (int i = 0; i < env->num_total_agents; i++) {
        bool scored = is_controllable(&env->agents[i]) && scored_pos < num_scored;
        int pos = scored ? scored_pos++ : background_pos++;
        if (env->agents[i].id == EGO_IDX) {
            env->ego_agent_idx = pos;
        }
        compacted[pos] = env->agents[i];
    }
    free(env->agents);
    env->agents = compacted;
    env->num_agents = num_scored;
    return num_scored > 0 ? 0 : -1;
}

static void free_drive(Drive *env) {
    for (int i = 0; env->agents != NULL && i < env->num_total_agents; i++) {
        Agent *agent = &env->agents[i];
        float *arrays[] = {
            agent->log_trajectory_x,
            agent->log_trajectory_y,
            agent->log_trajectory_z,
            agent->log_heading,
            agent->log_velocity_x,
            agent->log_velocity_y,
            agent->log_length,
            agent->log_width,
            agent->log_height,
            agent->route_entry_s,
            agent->route_exit_s};
        for (size_t k = 0; k < sizeof(arrays) / sizeof(arrays[0]); k++) {
            free(arrays[k]);
        }
        free(agent->log_valid);
        free(agent->route);
    }
    free(env->agents);
    for (int i = 0; env->road_polylines != NULL && i < env->num_road_polylines; i++) {
        RoadPolyline *road = &env->road_polylines[i];
        free(road->x);
        free(road->y);
        free(road->z);
        free(road->cum_lengths);
        free(road->exit_lanes);
    }
    free(env->road_polylines);
    for (int i = 0; env->traffic_elements != NULL && i < env->num_traffic_elements; i++) {
        free(env->traffic_elements[i].states);
        free(env->traffic_elements[i].controlled_lanes);
    }
    free(env->traffic_elements);
    free(env->grid_map.cell_entities_start);
    free(env->grid_map.cell_metrics);
    free(env->grid_map.cell_edges);
    free(env->grid_map.cell_edge_z0);
    free(env->active_red_tc_idx);
    free(env->active_red_tc_x);
    free(env->active_red_tc_y);
    free(env->active_stop_sign_idx);
    free(env->active_stop_sign_x);
    free(env->active_stop_sign_y);
}

// c_reset after set_agent_at_init_log_step; the scene's episode seed follows begin_episode_rng
static void c_reset(Drive *env) {
    env->timestep = INIT_STEP;
    Rng seed_stream_rng;
    rng_seed(&seed_stream_rng, SCENE_SEED);
    rng_seed(&env->rng_state, rng_next(&seed_stream_rng) >> 1);

    for (int i = 0; i < env->num_total_agents; i++) {
        Agent *agent = &env->agents[i];
        reset_agent_state(agent);
        if (agent->log_valid[INIT_STEP] != 1) {
            continue;
        }
        load_pose_from_log(agent, INIT_STEP, true);
        agent->sim_status = AGENT_SIM_STATUS_ACTIVE;
        // Background replayed agents follow their log and need no goals
        if (i >= env->num_agents) {
            continue;
        }
        if (!generate_new_goals_from_route(env, agent)) {
            terminate_agent(agent, AGENT_SIM_STATUS_REMOVED);
        }
    }
    build_step_traffic_controls(env);
    for (int i = 0; i < env->num_agents; i++) {
        if (env->agents[i].sim_status == AGENT_SIM_STATUS_ACTIVE) {
            compute_metrics(env, i);
        }
    }
}

// c_step with background agents moved first; returns false once the eval episode has ended
static void c_step(Drive *env) {
    env->timestep++;
    env->late_entry_open = ego_follows_log(env);
    for (int i = env->num_agents; i < env->num_total_agents; i++) {
        move_agent(env, i);
    }
    for (int i = 0; i < env->num_agents; i++) {
        move_agent(env, i);
    }
    build_step_traffic_controls(env);

    bool any_goal_reached = false;
    for (int i = 0; i < env->num_agents; i++) {
        Agent *agent = &env->agents[i];
        if (agent->sim_status == AGENT_SIM_STATUS_ACTIVE) {
            compute_metrics(env, i);
            any_goal_reached = any_goal_reached || agent->metrics_array[REACHED_GOAL_IDX] != 0.0f;
        }
    }
    if (env->timestep == SCENARIO_LENGTH || !any_goal_reached) {
        return;
    }
    // c_step_regen_goals: stale flags of agents inactive this step count too, as in Macadam
    for (int i = 0; i < env->num_agents; i++) {
        Agent *agent = &env->agents[i];
        if (agent->metrics_array[REACHED_GOAL_IDX] == 0.0f || roll_goals(env, agent)) {
            continue;
        }
        if (!generate_new_goals_from_route(env, agent)) {
            terminate_agent(agent, AGENT_SIM_STATUS_REMOVED);
        }
    }
}

// Records each (agent, kind) once, at the first step its metric is set, in replay_audit.py's order
static int record_events(Drive *env, int step, unsigned char *seen, int32_t *events, int capacity, int count) {
    for (int kind = 0; kind < EVENT_REMOVED_AT_RESET + 1; kind++) {
        for (int row = 0; row < env->num_agents; row++) {
            Agent *agent = &env->agents[row];
            bool hit = kind == EVENT_REMOVED_AT_RESET ? step == 0 && agent->sim_status != AGENT_SIM_STATUS_ACTIVE
                                                      : agent->metrics_array[kind] > 0.0f;
            if (!hit || seen[row * (EVENT_REMOVED_AT_RESET + 1) + kind]) {
                continue;
            }
            seen[row * (EVENT_REMOVED_AT_RESET + 1) + kind] = 1;
            if (count < capacity) {
                events[3 * count] = agent->id;
                events[3 * count + 1] = kind;
                events[3 * count + 2] = step;
            }
            count++;
        }
    }
    return count;
}

// Audits one binary held in memory. Writes up to `capacity` (agent id, kind, step) rows to `events` and returns
// the total event count; -1 when Macadam opens no scene for it, -2 when Macadam fails to load it.
// *num_active gets the replayed agents.
int audit_binary(const unsigned char *data, size_t size, int32_t *events, int capacity, int *num_active) {
    Drive env = {0};
    *num_active = 0;
    if (load_map_binary(data, size, &env) != 0 || env.log_length <= INIT_STEP) {
        free_drive(&env);
        return -2;
    }
    if (populate_agents(&env) != 0) {
        free_drive(&env);
        return -1;
    }
    if (init_grid_map(&env) != 0) {
        free_drive(&env);
        return -2;
    }
    int traffic_slots = env.num_traffic_elements + 1;
    env.active_red_tc_idx = malloc(traffic_slots * sizeof(int));
    env.active_red_tc_x = malloc(traffic_slots * sizeof(float));
    env.active_red_tc_y = malloc(traffic_slots * sizeof(float));
    env.active_stop_sign_idx = malloc(traffic_slots * sizeof(int));
    env.active_stop_sign_x = malloc(traffic_slots * sizeof(float));
    env.active_stop_sign_y = malloc(traffic_slots * sizeof(float));
    unsigned char *seen = calloc((size_t) env.num_agents * (EVENT_REMOVED_AT_RESET + 1), 1);
    if (seen == NULL || env.active_red_tc_idx == NULL || env.active_red_tc_x == NULL || env.active_red_tc_y == NULL
        || env.active_stop_sign_idx == NULL || env.active_stop_sign_x == NULL || env.active_stop_sign_y == NULL) {
        free(seen);
        free_drive(&env);
        return -1;
    }

    *num_active = env.num_agents;
    c_reset(&env);
    int count = record_events(&env, 0, seen, events, capacity, 0);
    for (int step = 1; step < env.agents[0].trajectory_size && env.timestep < SCENARIO_LENGTH; step++) {
        c_step(&env);
        count = record_events(&env, step, seen, events, capacity, count);
    }
    free(seen);
    free_drive(&env);
    return count;
}
