// One thread owns a complete frozen normal field. The immutable tables prepended
// by the runner come from ash-sim's Case constructor. Compile without FMA.
constexpr double DT = 1.0 / 30.0;
constexpr double EPS = 1e-9;
#define NEVER (__longlong_as_double(0xfff0000000000000ULL))
struct Fighter {
    double hp, cd, damage, taken, attacks, last_hit, last_attack;
    __device__ void strike(Fighter& foe, double atk, double defense, double time) {
        last_attack = time;
        attacks++;
        const double before = foe.hp;
        foe.hp = fmax(0., before - fmax(atk - defense, atk * .05));
        const double dealt = before - foe.hp;
        damage += dealt;
        foe.taken += dealt;
        foe.last_hit = time;
    }
};
struct Enemy {
    Fighter body;
    double x, y, stand;
    int waypoint, air_leg;
    bool alive, blocked, swing, moving, speedup;
    __device__ bool contact() const {
        const double dx = x - OP_X, dy = y - OP_Y;
        return dx * dx + dy * dy < .49999037;
    }
    __device__ bool in_range() const {
        const double dx = fmax(fabs(x - OP_X) - .5, 0.);
        const double dy = fmax(fabs(y - OP_Y) - .5, 0.);
        return dx < .1 - EPS && dy < .1 - EPS && dx*dx + dy*dy < .1*.1;
    }
    __device__ bool fly(double speed) {
        double budget = DT;
        moving = true;
        while (budget > EPS) {
            const double dx = AIR[air_leg][1] - x, dy = AIR[air_leg][0] - y;
            const double length = sqrt(dx*dx + dy*dy), dist = speed * budget;
            waypoint = 0;
            if (length > dist) {
                x += dx / length * dist;
                y += dy / length * dist;
                break;
            }
            x = AIR[air_leg][1]; y = AIR[air_leg][0]; waypoint = 1;
            if (air_leg + 1 == AIR_COUNT) return true;
            air_leg++;
            budget = (dist - length) / speed;
        }
        return false;
    }
    __device__ bool walk(const EnemyDef& def, bool can_block) {
        if (def.flying) return fly(def.speed * .5);
        double dist = def.speed * (speedup ? SPEED_MUL : 1.) * .5 * DT;
        moving = true;
        while (dist > EPS && waypoint < PATH_COUNT) {
            const double dx = PATH[waypoint][1] - x, dy = PATH[waypoint][0] - y;
            const double length = sqrt(dx*dx + dy*dy);
            if (length <= dist) {
                x = PATH[waypoint][1]; y = PATH[waypoint][0];
                dist -= length;
                waypoint++;
            } else {
                x += dx / length * dist;
                y += dy / length * dist;
                dist = 0.;
            }
            if (can_block && contact()) {
                blocked = true;
                moving = false;
                break;
            }
        }
        return waypoint == PATH_COUNT;
    }
};
__device__ Fighter fighter(double hp) {return {hp, 0., 0., 0., 0., NEVER, NEVER};}
__device__ double countdown(double cd) {return cd - DT > EPS ? cd - DT : 0.;}

struct Field {
    int ticks, spawned, killed, leaked, blocked, reason, casts;
    double dp, sp, left, last_start;
    Fighter ally;
    Enemy enemies[N];
    int leaks[N];

    __device__ int target() const {
        int best = -1;
        double distance = 0.;
        for (int i=0; i<spawned; i++) {
            const Enemy& e = enemies[i];
            if (!e.alive || DEFS[KINDS[i]].flying || (!e.blocked && !e.in_range())) continue;
            const double dx = PATH[e.waypoint][1]-e.x, dy = PATH[e.waypoint][0]-e.y;
            const double remaining = sqrt(dx*dx+dy*dy) + SUFFIX[e.waypoint];
            if (best < 0 || (e.blocked && !enemies[best].blocked) ||
                (e.blocked == enemies[best].blocked && remaining < distance)) {
                best=i;
                distance=remaining;
            }
        }
        return best;
    }
    __device__ void step() {
        const double time=ticks*DT;
        while (spawned<N && TIMES[spawned]<=time+EPS) {
            Enemy& e=enemies[spawned];
            e.body=fighter(DEFS[KINDS[spawned]].hp);
            e.x=START_X; e.y=START_Y; e.stand=NEVER; e.alive=true;
            spawned++;
        }
        dp=fmin(dp+DP_RATE*DT,DP_MAX);
        const int commit=ally.cd<=DT+EPS ? target() : -1;
        for (int i=0;i<spawned;i++) {
            Enemy& e=enemies[i];
            if (!e.alive) continue;
            const EnemyDef& d=DEFS[KINDS[i]];
            const double prev=e.body.cd;
            e.body.cd=countdown(prev);
            if (e.blocked && e.body.cd<=d.wind+EPS) {
                if (!e.swing) {
                    e.swing=true;
                    if (prev<d.wind) e.body.cd=d.wind;
                }
                if (e.body.cd<=0.) {
                    e.swing=false;
                    e.body.strike(ally,d.atk,OP_DEF*(left>0. ? 1.+DEF_PCT : 1.),time);
                    if (sp==COST && left==0.) {
                        left=DURATION; sp=0.; casts++; last_start=time;
                        const double max_hp=OP_HP*(1.+HP_PCT);
                        ally.hp=fmin(ally.hp*(max_hp/OP_HP),max_hp);
                    }
                    e.body.cd=d.interval;
                    e.stand=time+d.rest;
                }
            }
            if (e.blocked) continue;
            const bool can_block=!d.flying && blocked+d.weight<=OP_BLOCK;
            if (can_block && e.contact()) {
                e.blocked=true; e.moving=false;
            } else if (e.walk(d,can_block)) {
                e.alive=false; leaks[leaked++]=KINDS[i];
            }
            if (e.blocked) blocked+=d.weight;
        }
        if (left>0.) {
            left-=DT;
            if (left<=EPS) {
                left=0.;
                const double max_hp=OP_HP*(1.+HP_PCT);
                ally.hp=fmin(ally.hp*(OP_HP/max_hp),OP_HP);
            }
        }
        if (left==0.) {
            sp+=RECOVERY*DT;
            if (sp>COST-EPS) sp=COST;
        }
        ally.cd=countdown(ally.cd);
        if (ally.cd==0.) {
            int i=target();
            if (i<0 && commit>=0 && enemies[commit].alive) i=commit;
            if (i>=0) {
                Enemy& e=enemies[i];
                const EnemyDef& d=DEFS[KINDS[i]];
                ally.strike(e.body,OP_ATK,d.defense,time);
                ally.cd=OP_INTERVAL;
                if (e.body.hp==0.) {
                    killed++; e.alive=false;
                    if (e.blocked) {blocked-=d.weight; e.blocked=false;}
                }
            }
        }
        for (int i=0;i<spawned;i++) {
            Enemy& e=enemies[i];
            if (e.alive && !DEFS[KINDS[i]].flying && !e.speedup)
                e.speedup=SPEED_TILES[(int)round(e.y)-9][(int)round(e.x)];
        }
        ticks++;
        if (killed+leaked==N) reason=1;
        else if (ticks*DT>=LIMIT-EPS) {
            reason=2;
            for (int i=0;i<spawned;i++) if (enemies[i].alive) leaks[leaked++]=KINDS[i];
        }
    }
    __device__ void save_fighter(double*& p, const Fighter& f) const {
        *p++=f.hp; *p++=f.cd; *p++=f.damage; *p++=f.taken; *p++=f.attacks;
        *p++=f.last_hit; *p++=f.last_attack;
    }
    __device__ void trace(double* p) const {
        *p++=ticks; *p++=killed; *p++=leaked; *p++=reason; *p++=FIELD_SEED;
        *p++=dp; *p++=sp; *p++=left; *p++=last_start; *p++=casts; *p++=spawned;
        save_fighter(p,ally);
        for (int i=0;i<N;i++) *p++=leaks[i];
        for (int i=0;i<N;i++) {
            const Enemy& e=enemies[i];
            *p++=e.x; *p++=e.y; *p++=e.stand; *p++=e.waypoint; *p++=e.air_leg;
            *p++=e.alive; *p++=e.blocked; *p++=e.swing; *p++=e.moving; *p++=e.speedup;
            save_fighter(p,e.body);
        }
    }
};

extern "C" __global__ void battle(unsigned* result, double* trace, int count, int trace_ticks) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=count) return;
    Field f{};
    f.ally=fighter(OP_HP); f.dp=DP_INIT; f.last_start=NEVER;
    while (!f.reason) {
        f.step();
        if (trace_ticks && i==0 && f.ticks<=trace_ticks)
            f.trace(trace+(f.ticks-1)*(18+18*N));
    }
    result[4*i]=f.ticks; result[4*i+1]=f.killed; result[4*i+2]=f.leaked; result[4*i+3]=1;
}

extern "C" __global__ void field_layout(int* bytes) { *bytes = sizeof(Field); }

// Each group consists of independent matches with the same immutable Case.
extern "C" __global__ void advance(Field* states, int* rows, int size, int ticks, int reset) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=size) return;
    Field f;
    if (reset) {
        f=Field{};
        f.ally=fighter(OP_HP);
        f.dp=DP_INIT;
        f.last_start=NEVER;
    } else {
        f=states[i];
    }
    for (int elapsed=0; !f.reason && (ticks<0 || elapsed<ticks); elapsed++) f.step();
    states[i]=f;
    rows[4*i]=f.ticks; rows[4*i+1]=f.killed; rows[4*i+2]=f.leaked; rows[4*i+3]=(f.reason!=0);
}
