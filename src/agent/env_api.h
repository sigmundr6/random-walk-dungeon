#pragma once

#include <stdint.h>

#if defined(_WIN32)
#  if defined(DUNGEON_ENV_EXPORTS)
#    define DUNGEON_API __declspec(dllexport)
#  else
#    define DUNGEON_API __declspec(dllimport)
#  endif
#else
#  define DUNGEON_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct DungeonBatchEnv DungeonBatchEnv;
typedef struct DungeonDestEnv DungeonDestEnv;
typedef struct DungeonDestSearch DungeonDestSearch;

typedef struct DungeonSearchOptions {
    int32_t sims;
    int32_t top_m;
    int32_t leaf_mode;       /* 0 = value, 1 = playout */
    int32_t backup_mode;     /* 0 = mean, 1 = max */
    float gumbel_scale;
    float max_visit_init;
    float value_scale;
    int32_t max_nodes;
    uint64_t seed;
    int32_t vary_conditions;
} DungeonSearchOptions;

typedef struct DungeonShopOverrides {
    double price_scale;
    double time_rate_scale;
    double health_rate_scale;
    double time_amount_fraction;
    double health_amount_fraction;
    int32_t time_stock;
    int32_t health_stock;
    int32_t floor_per_shop;
    double price_growth;
    int32_t buying_disabled;
} DungeonShopOverrides;

typedef struct DungeonConditions {
    double time_slack;
    double monster_chance;
    double hazard_chance;
} DungeonConditions; /* NULL = defaults; negative field = keep stage default */

DUNGEON_API int dungeon_near_size(void);
DUNGEON_API int dungeon_near_channels(void);
DUNGEON_API int dungeon_far_size(void);
DUNGEON_API int dungeon_far_channels(void);
DUNGEON_API int dungeon_num_features(void);
DUNGEON_API int dungeon_num_actions(void);
DUNGEON_API int dungeon_stage_count(void);
DUNGEON_API int dungeon_base_stage_count(void);

DUNGEON_API const char* dungeon_stage_name(int stage);
DUNGEON_API const char* dungeon_near_channel_name(int ch);
DUNGEON_API const char* dungeon_far_channel_name(int ch);
DUNGEON_API const char* dungeon_number_name(int idx);
DUNGEON_API const char* dungeon_last_error(void);

DUNGEON_API DungeonBatchEnv* dungeon_env_create_train(int num_envs, int num_threads, uint64_t seed,
                                                      const float* stage_weights, int num_weights);
DUNGEON_API DungeonBatchEnv* dungeon_env_create_eval(int num_envs, int num_threads,
                                                     const int32_t* stages, const uint64_t* seeds);
DUNGEON_API void dungeon_env_destroy(DungeonBatchEnv* env);

DUNGEON_API int dungeon_env_set_stage_weights(DungeonBatchEnv* env, const float* weights,
                                              int count);

DUNGEON_API int dungeon_env_set_vary_conditions(DungeonBatchEnv* env, int vary);

DUNGEON_API int dungeon_env_set_safe_mask(DungeonBatchEnv* env, int enabled);

DUNGEON_API int dungeon_env_teacher(DungeonBatchEnv* env, const uint8_t* select,
                                    int32_t* action_out, float* return_out);

DUNGEON_API int dungeon_env_reset(DungeonBatchEnv* env, float* near_out, float* far_out,
                                  float* numbers_out, uint8_t* legal_mask_out);

DUNGEON_API int dungeon_env_step(DungeonBatchEnv* env, const int32_t* actions, float* near_out,
                                 float* far_out, float* numbers_out, uint8_t* legal_mask_out,
                                 float* reward_out, uint8_t* done_out, int32_t* score_out,
                                 int32_t* gold_out, int32_t* status_out, int32_t* moves_out,
                                 uint64_t* seed_out, int32_t* stage_out, int32_t* total_gold_out);

DUNGEON_API int dungeon_greedy_score(int stage, uint64_t seed);
DUNGEON_API int dungeon_optimal_score(int stage, uint64_t seed);

DUNGEON_API int dungeon_greedy_scores_batch(int count, const int32_t* stages,
                                            const uint64_t* seeds, int num_threads,
                                            int32_t* out_scores);
DUNGEON_API int dungeon_optimal_scores_batch(int count, const int32_t* stages,
                                             const uint64_t* seeds, int num_threads,
                                             int32_t* out_scores);

DUNGEON_API int dungeon_dest_slots(void);
DUNGEON_API int dungeon_dest_features(void);
DUNGEON_API const char* dungeon_dest_feature_name(int idx);

DUNGEON_API DungeonDestEnv* dungeon_dest_create_train(int num_envs, int num_threads, uint64_t seed,
                                                      const float* stage_weights, int num_weights);
DUNGEON_API DungeonDestEnv* dungeon_dest_create_eval(int num_envs, int num_threads,
                                                     const int32_t* stages, const uint64_t* seeds);
DUNGEON_API void dungeon_dest_destroy(DungeonDestEnv* env);

DUNGEON_API int dungeon_dest_set_stage_weights(DungeonDestEnv* env, const float* weights,
                                               int count);
DUNGEON_API int dungeon_dest_set_vary_conditions(DungeonDestEnv* env, int vary);
DUNGEON_API int dungeon_dest_set_shop_fraction(DungeonDestEnv* env, double fraction);
DUNGEON_API void dungeon_default_shop_overrides(DungeonShopOverrides* out);
DUNGEON_API int dungeon_dest_set_shop_overrides(DungeonDestEnv* env,
                                                const DungeonShopOverrides* overrides);

DUNGEON_API int dungeon_dest_reset(DungeonDestEnv* env, float* near_out, float* far_out,
                                   float* numbers_out, uint8_t* mask_out, float* cand_out,
                                   float* pair_out, int32_t* cell_out);

DUNGEON_API int dungeon_dest_step(DungeonDestEnv* env, const int32_t* actions, float* near_out,
                                  float* far_out, float* numbers_out, uint8_t* mask_out,
                                  float* cand_out, float* pair_out, int32_t* cell_out,
                                  float* reward_out, uint8_t* done_out, int32_t* score_out,
                                  int32_t* gold_out, int32_t* status_out, int32_t* moves_out,
                                  int32_t* decisions_out, uint64_t* seed_out, int32_t* stage_out,
                                  int32_t* total_gold_out, int32_t* time_units_bought_out,
                                  int32_t* health_units_bought_out, int32_t* gold_spent_out,
                                  int32_t* damage_taken_out, int32_t* final_health_out,
                                  int32_t* guarded_gold_out);

DUNGEON_API DungeonDestSearch* dungeon_search_create_train(
    int num_games, int num_threads, const DungeonSearchOptions* opts,
    const float* stage_weights, int num_weights);
DUNGEON_API DungeonDestSearch* dungeon_search_create_eval(
    int num_games, int num_threads, const DungeonSearchOptions* opts,
    const int32_t* stages, const uint64_t* seeds);
DUNGEON_API void dungeon_search_destroy(DungeonDestSearch* search);

DUNGEON_API int dungeon_search_set_stage_weights(DungeonDestSearch* search,
                                                 const float* weights, int count);
DUNGEON_API int dungeon_search_set_vary_conditions(DungeonDestSearch* search, int vary);
DUNGEON_API int dungeon_search_set_shop_fraction(DungeonDestSearch* search, double fraction);
DUNGEON_API int dungeon_search_set_shop_overrides(DungeonDestSearch* search,
                                                  const DungeonShopOverrides* overrides);
DUNGEON_API int dungeon_search_set_conditions(DungeonDestSearch* search,
                                              const DungeonConditions* conditions);
DUNGEON_API int dungeon_search_set_record_actions(DungeonDestSearch* search, int enabled);
DUNGEON_API int dungeon_search_actions(DungeonDestSearch* search, int game, int32_t* out,
                                       int capacity);
DUNGEON_API int dungeon_search_decision_ends(DungeonDestSearch* search, int game, int32_t* out,
                                             int capacity);
DUNGEON_API const char* dungeon_level_json(int stage, uint64_t seed,
                                           const DungeonConditions* conditions);
DUNGEON_API int dungeon_greedy_actions(int stage, uint64_t seed,
                                       const DungeonConditions* conditions, int32_t* out,
                                       int capacity);
DUNGEON_API int dungeon_replay(int stage, uint64_t seed, const DungeonConditions* conditions,
                               const int32_t* actions, int count, int32_t* trace_out);
DUNGEON_API int dungeon_search_reset(DungeonDestSearch* search);

DUNGEON_API int dungeon_search_advance(
    DungeonDestSearch* search,
    int prev_count, const float* prev_logits, const float* prev_values,
    int32_t* eval_count_out, int32_t* eval_game_ids_out,
    float* eval_near_out, float* eval_far_out, float* eval_numbers_out,
    uint8_t* eval_mask_out, float* eval_cand_out, float* eval_pair_out,
    int32_t* eval_cell_out,
    int32_t* done_count_out, int32_t* done_game_ids_out,
    int32_t* done_score_out, int32_t* done_gold_out, int32_t* done_status_out,
    int32_t* done_moves_out, int32_t* done_decisions_out,
    uint64_t* done_seed_out, int32_t* done_stage_out,
    int32_t* done_total_gold_out, int32_t* done_init_playout_score_out,
    int32_t* dec_count_out, int32_t* dec_game_ids_out,
    float* dec_near_out, float* dec_far_out, float* dec_numbers_out,
    uint8_t* dec_mask_out, float* dec_cand_out, float* dec_pair_out,
    int32_t* dec_cell_out, float* dec_policy_out, int32_t* dec_action_out,
    int32_t* dec_gold_out, float* dec_scale_out,
    int32_t* done_time_units_bought_out, int32_t* done_health_units_bought_out,
    int32_t* done_gold_spent_out, int32_t* done_damage_taken_out,
    int32_t* done_final_health_out, int32_t* done_guarded_gold_out);

DUNGEON_API int64_t dungeon_search_total_net_evals(DungeonDestSearch* search);
DUNGEON_API int64_t dungeon_search_total_decisions(DungeonDestSearch* search);
DUNGEON_API int32_t dungeon_search_game_max_nodes(DungeonDestSearch* search, int game_idx);

#ifdef __cplusplus
}
#endif
