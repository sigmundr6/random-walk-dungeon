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

DUNGEON_API int dungeon_dest_reset(DungeonDestEnv* env, float* near_out, float* far_out,
                                   float* numbers_out, uint8_t* mask_out, float* cand_out,
                                   float* pair_out, int32_t* cell_out);

DUNGEON_API int dungeon_dest_step(DungeonDestEnv* env, const int32_t* actions, float* near_out,
                                  float* far_out, float* numbers_out, uint8_t* mask_out,
                                  float* cand_out, float* pair_out, int32_t* cell_out,
                                  float* reward_out, uint8_t* done_out, int32_t* score_out,
                                  int32_t* gold_out, int32_t* status_out, int32_t* moves_out,
                                  int32_t* decisions_out, uint64_t* seed_out, int32_t* stage_out,
                                  int32_t* total_gold_out);

#ifdef __cplusplus
}
#endif
