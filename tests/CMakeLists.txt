cmake_minimum_required(VERSION 3.10)

enable_testing()

# Google Test is now fetched via FetchContent in root CMakeLists.txt
# Use GTest::gtest_main and GTest::gtest targets
include_directories(${CMAKE_SOURCE_DIR}/src)

# ============================================================================
# Core Component Tests - Now using libraries
# ============================================================================

# Tokenizer tests
add_executable(runTests tokenizer_test.cpp)
target_link_libraries(runTests adai_nlp GTest::gtest_main)
add_test(NAME TokenizerTests COMMAND runTests)

# Tokenizer error handling tests (TD-002)
add_executable(tokenizerErrorHandlingTests tokenizer_error_handling_test.cpp)
target_link_libraries(tokenizerErrorHandlingTests adai_nlp GTest::gtest_main)
add_test(NAME TokenizerErrorHandlingTests COMMAND tokenizerErrorHandlingTests)

# Matrix tests
add_executable(matrixTests matrix_test.cpp)
target_link_libraries(matrixTests adai_core GTest::gtest_main)
add_test(NAME MatrixTests COMMAND matrixTests)

# Matrix SIMD tests (TD-007)
add_executable(matrixSIMDTests matrix_simd_test.cpp)
target_link_libraries(matrixSIMDTests adai_core GTest::gtest_main)
add_test(NAME MatrixSIMDTests COMMAND matrixSIMDTests)
# TD-434: the same suite with the generic (non-AVX2) multiply kernel forced, so it is tested on
# AVX2 machines too.
add_test(NAME MatrixSIMDTestsGenericKernel COMMAND matrixSIMDTests)
set_tests_properties(MatrixSIMDTestsGenericKernel PROPERTIES ENVIRONMENT "ADAI_MATMUL_KERNEL=generic")

# Quantization tests (TD-075 — ASYMMETRIC_INT8 int8_t storage/sign-extension fix)
add_executable(quantizationTests quantization_test.cpp)
target_link_libraries(quantizationTests adai_core GTest::gtest_main)
add_test(NAME QuantizationTests COMMAND quantizationTests)

# Activation tests
add_executable(activationTests activation_test.cpp)
target_link_libraries(activationTests adai_core GTest::gtest_main)
add_test(NAME ActivationTests COMMAND activationTests)

# Optimizer tests
add_executable(optimizerTests optimizer_test.cpp)
target_link_libraries(optimizerTests adai_core GTest::gtest_main)
add_test(NAME OptimizerTests COMMAND optimizerTests)

# SIGReg tests (TD-175 / LJ-1a)
add_executable(sigregTests sigreg_test.cpp)
target_link_libraries(sigregTests adai_lejepa adai_core GTest::gtest_main)
add_test(NAME SIGRegTests COMMAND sigregTests)

# Predictor tests (TD-176 / LJ-1b)
add_executable(predictorTests predictor_test.cpp)
target_link_libraries(predictorTests adai_lejepa adai_core GTest::gtest_main)
add_test(NAME PredictorTests COMMAND predictorTests)

# LeJEPAEncoder tests (TD-177 / LJ-2a) — same library set llmencoderTests needs, since
# LeJEPAEncoder mirrors LLMEncoder's own composition. Compiles LLMEncoder.cpp directly (same
# "include implementation" pattern llmencoderTests itself uses) since the drop-in-shape test
# below constructs a real LLMEncoder to compare against.
add_executable(lejepaencoderTests
    lejepaencoder_test.cpp
    ../src/LLMEncoder.cpp
)
target_link_libraries(lejepaencoderTests
    adai_lejepa
    adai_nlp
    adai_transformer
    adai_attention
    adai_feedforward
    adai_layers
    adai_core
    GTest::gtest_main
)
add_test(NAME LeJEPAEncoderTests COMMAND lejepaencoderTests)

# HippocampalMemory tests (TD-179 / HM-1)
# HippocampalMemory now lives in adai_core (see that library's own CMake comment for why —
# DecoderBlock, in adai_transformer, needs it too, and adai_lejepa depends on adai_transformer).
add_executable(hippocampalMemoryTests hippocampalmemory_test.cpp)
target_link_libraries(hippocampalMemoryTests adai_core GTest::gtest_main)
add_test(NAME HippocampalMemoryTests COMMAND hippocampalMemoryTests)

# MnsJsonHelpers tests (TD-037 — pure Qt-free logic extracted from MnsManagerGUI)
add_executable(mnsjsonhelpersTests mnsjsonhelpers_test.cpp)
target_link_libraries(mnsjsonhelpersTests GTest::gtest_main)
target_include_directories(mnsjsonhelpersTests PRIVATE ${CMAKE_SOURCE_DIR}/external)  # TD-452: nlohmann/json
add_test(NAME MnsJsonHelpersTests COMMAND mnsjsonhelpersTests)

# ChatbotGuiLogic tests (TD-037 — pure Qt-free logic extracted from ChatbotGUI)
add_executable(chatbotguilogicTests chatbotguilogic_test.cpp ../src/ConversationFormat.cpp)
target_link_libraries(chatbotguilogicTests GTest::gtest_main)
add_test(NAME ChatbotGuiLogicTests COMMAND chatbotguilogicTests)

# ChatbotGuiLaunchEnv tests (TD-264 — the environment the chatbot_gui wrapper builds; no Qt needed)
add_executable(chatbotguilaunchenvTests chatbotguilaunchenv_test.cpp ../src/ChatbotGuiLaunchEnv.cpp)
target_link_libraries(chatbotguilaunchenvTests GTest::gtest_main)
add_test(NAME ChatbotGuiLaunchEnvTests COMMAND chatbotguilaunchenvTests)

# ChatbotClient tests (TD-260: the HTTP session shared by the chatbot CLI and chatbot_gui), against a stub server
add_executable(chatbotclientTests chatbotclient_test.cpp ../src/ChatbotClient.cpp)
target_include_directories(chatbotclientTests PRIVATE ${HTTPLIB_INCLUDE_DIR} ${CMAKE_SOURCE_DIR}/external)
find_package(Threads)
target_link_libraries(chatbotclientTests GTest::gtest_main Threads::Threads)
add_test(NAME ChatbotClientTests COMMAND chatbotclientTests)

# ============================================================================
# Layer Tests
# ============================================================================

# LayerNorm tests
add_executable(layernormTests layernorm_test.cpp)
target_link_libraries(layernormTests adai_layers GTest::gtest_main)
add_test(NAME LayerNormTests COMMAND layernormTests)

# PositionalEncoding tests
add_executable(positionalencodingTests positionalencoding_test.cpp)
target_link_libraries(positionalencodingTests adai_layers GTest::gtest_main)
add_test(NAME PositionalEncodingTests COMMAND positionalencodingTests)

# SpecialTokens tests (header-only; no adai lib dependency)
add_executable(specialtokensTests specialtokens_test.cpp)
target_link_libraries(specialtokensTests GTest::gtest_main)
add_test(NAME SpecialTokensTests COMMAND specialtokensTests)

# TokenEmbedding tests
add_executable(tokenembeddingTests tokenembedding_test.cpp)
target_link_libraries(tokenembeddingTests adai_layers GTest::gtest_main)
add_test(NAME TokenEmbeddingTests COMMAND tokenembeddingTests)

# ============================================================================
# Attention Tests
# ============================================================================

# MultiHeadAttention tests
add_executable(multiheadattentionTests multiheadattention_test.cpp)
target_link_libraries(multiheadattentionTests adai_attention GTest::gtest_main)
add_test(NAME MultiHeadAttentionTests COMMAND multiheadattentionTests)

# CrossAttention tests
add_executable(crossattentionTests crossattention_test.cpp)
target_link_libraries(crossattentionTests adai_attention GTest::gtest_main)
add_test(NAME CrossAttentionTests COMMAND crossattentionTests)

# ============================================================================
# Feed-Forward Tests
# ============================================================================

# FeedForward tests
add_executable(feedforwardTests feedforward_test.cpp)
target_link_libraries(feedforwardTests adai_feedforward GTest::gtest_main)
add_test(NAME FeedForwardTests COMMAND feedforwardTests)

# ============================================================================
# Transformer Block Tests
# ============================================================================

# EncoderBlock tests
add_executable(encoderblockTests encoderblock_test.cpp)
target_link_libraries(encoderblockTests adai_transformer GTest::gtest_main)
add_test(NAME EncoderBlockTests COMMAND encoderblockTests)

# DecoderBlock tests
add_executable(decoderblockTests decoderblock_test.cpp)
target_link_libraries(decoderblockTests adai_transformer GTest::gtest_main)
add_test(NAME DecoderBlockTests COMMAND decoderblockTests)

# TD-344: block dropout (the component, the blocks' backward with dropout, model-level switching).
add_executable(initRngTests init_rng_test.cpp)
target_link_libraries(initRngTests adai_models adai_lejepa GTest::gtest_main)
add_test(NAME InitRngTests COMMAND initRngTests)

add_executable(dropoutTests dropout_test.cpp)
target_link_libraries(dropoutTests adai_models GTest::gtest_main)
add_test(NAME DropoutTests COMMAND dropoutTests)

# ============================================================================
# Model Tests
# ============================================================================

# LanguageModelHead tests
add_executable(languagemodelheadTests languagemodelhead_test.cpp)
target_link_libraries(languagemodelheadTests adai_models GTest::gtest_main)
add_test(NAME LanguageModelHeadTests COMMAND languagemodelheadTests)

# Decoder tests
add_executable(decoderTests decoder_test.cpp)
target_link_libraries(decoderTests adai_models GTest::gtest_main)
add_test(NAME DecoderTests COMMAND decoderTests)

# EncoderDecoderModel tests
add_executable(encoderdecoderTests encoderdecoder_test.cpp)
target_link_libraries(encoderdecoderTests adai_models adai_nlp GTest::gtest_main)
add_test(NAME EncoderDecoderTests COMMAND encoderdecoderTests)

# RLHFTrainer tests (TD-038 — real RewardModel/PPOOptimizer integration against a live policy)
add_executable(rlhftrainerTests
    rlhftrainer_test.cpp
    ../src/RLHFTrainer.cpp
)
target_link_libraries(rlhftrainerTests adai_models adai_nlp GTest::gtest_main)
add_test(NAME RLHFTrainerTests COMMAND rlhftrainerTests)

# LLMEncoder tests
add_executable(llmencoderTests 
    llmencoder_test.cpp
    ../src/LLMEncoder.cpp  # Include implementation
)
target_link_libraries(llmencoderTests 
    adai_models
    adai_nlp
    adai_transformer
    adai_attention
    adai_feedforward
    adai_layers
    adai_core
    GTest::gtest_main
)
add_test(NAME LLMEncoderTests COMMAND llmencoderTests)

# ============================================================================
# NLP Component Tests
# ============================================================================

# TextGenerator tests
add_executable(textgeneratorTests textgenerator_test.cpp)
target_link_libraries(textgeneratorTests adai_nlp GTest::gtest_main)
add_test(NAME TextGeneratorTests COMMAND textgeneratorTests)

# ConversationContext tests
add_executable(conversationcontextTests conversationcontext_test.cpp)
target_link_libraries(conversationcontextTests adai_nlp GTest::gtest_main)
add_test(NAME ConversationContextTests COMMAND conversationcontextTests)

# ConversationFormat tests (TD-266 — the serialized conversation format, shared with chatbot_gui)
add_executable(conversationformatTests conversationformat_test.cpp)
target_link_libraries(conversationformatTests adai_nlp GTest::gtest_main)
add_test(NAME ConversationFormatTests COMMAND conversationformatTests)

# Inference Optimization tests (KV Cache, Batch Processing, Profiling)
add_executable(inferenceOptimizationTests inference_optimization_test.cpp)
target_link_libraries(inferenceOptimizationTests adai_models adai_nlp GTest::gtest_main)
add_test(NAME InferenceOptimizationTests COMMAND inferenceOptimizationTests)

# TD-421/TD-422: direct KVCache tests
add_executable(kvcacheTests kvcache_test.cpp)
target_link_libraries(kvcacheTests adai_core GTest::gtest_main)
target_include_directories(kvcacheTests PRIVATE ${CMAKE_SOURCE_DIR}/src)
add_test(NAME KVCacheTests COMMAND kvcacheTests)

# TD-423: checked binary checkpoint I/O
add_executable(binaryioTests binaryio_test.cpp)
target_link_libraries(binaryioTests adai_core GTest::gtest_main)
target_include_directories(binaryioTests PRIVATE ${CMAKE_SOURCE_DIR}/src)
add_test(NAME BinaryIOTests COMMAND binaryioTests)

# ============================================================================
# Application Tests
# ============================================================================

# ChatbotTrainer tests (comprehensive unit tests with header support)
add_executable(chatbottrainerTests 
    chatbottrainer_test.cpp
    ../src/ChatbotTrainer.cpp  # Include implementation
)
target_link_libraries(chatbottrainerTests
    adai_models
    adai_nlp
    adai_transformer
    adai_attention
    adai_feedforward
    adai_layers
    adai_core
    GTest::gtest_main
)
add_test(NAME ChatbotTrainerTests COMMAND chatbottrainerTests)

# ChatbotCLI tests (unit tests for command parsing and helper functions)
add_executable(chatbotcliTests chatbotcli_test.cpp)
target_link_libraries(chatbotcliTests GTest::gtest_main)
add_test(NAME ChatbotCLITests COMMAND chatbotcliTests)

# ChatbotCLI improved tests (full unit tests with header support)
# TD-053: also links adai_api (ChatbotAPI) so this binary can start a real ChatbotAPI server on
# a background thread and drive a real ChatbotCLI's /save and /load against it end-to-end —
# same style as trainer_admin_api_test.cpp's real-server-real-client tests, not a mocked HTTP
# layer, since /save and /load are now real network round-trips (see ChatbotCLI.cpp).
add_executable(chatbotcliImprovedTests
    chatbotcli_improved_test.cpp
    chatbotcli_header_test.cpp  # TD-259: includes only ChatbotCLI.hpp
    ../src/ChatbotCLI.cpp  # Include implementation
    ../src/ChatbotClient.cpp  # TD-260: the HTTP session ChatbotCLI uses
    ../src/Config.cpp
    ../src/GenerationSettings.cpp  # TD-254: Config.cpp uses the shared generation limits
)
target_link_libraries(chatbotcliImprovedTests
    adai_models
    adai_nlp
    adai_api
    GTest::gtest_main
)
if(HTTPLIB_INCLUDE_DIR)
    target_include_directories(chatbotcliImprovedTests PRIVATE ${HTTPLIB_INCLUDE_DIR})
endif()
# nlohmann/json (vendored): request bodies are parsed strictly (TD-257).
target_include_directories(chatbotcliImprovedTests PRIVATE ${CMAKE_SOURCE_DIR}/external)
add_test(NAME ChatbotCLIImprovedTests COMMAND chatbotcliImprovedTests)

# Dataset tests retired with src/Dataset.hpp (TD-315, October 11, 2026)

# MetricsTracker tests (training metrics tracking)
add_executable(metricstrackerTests metricstracker_test.cpp)
target_link_libraries(metricstrackerTests GTest::gtest_main)
add_test(NAME MetricsTrackerTests COMMAND metricstrackerTests)

# CheckpointManager retired (TD-168) -- see TECHNICAL_DEBT.md's resolved archive.

# ============================================================================
# Service Infrastructure Tests (Daemon Service - TD Future Enhancements)
# ============================================================================

# Config tests (Configuration loading, validation, hot-reload)
add_executable(configTests 
    config_test.cpp
    ../src/Config.cpp
    ../src/GenerationSettings.cpp  # TD-254: Config.cpp uses the shared generation limits
    ../src/Logger.cpp
)
target_link_libraries(configTests 
    spdlog::spdlog
    GTest::gtest_main
)
add_test(NAME ConfigTests COMMAND configTests)

# TD-290: start-up config messages reach the log file (its own binary: needs a logger nobody has set up)
add_executable(configStartupLogTests config_startup_log_test.cpp ../src/Config.cpp ../src/GenerationSettings.cpp ../src/Logger.cpp)
target_link_libraries(configStartupLogTests spdlog::spdlog GTest::gtest_main)
add_test(NAME ConfigStartupLogTests COMMAND configStartupLogTests)

# Logger tests (Structured logging, file rotation, level filtering)
add_executable(loggerTests 
    logger_test.cpp
    ../src/Logger.cpp
)
target_link_libraries(loggerTests 
    spdlog::spdlog
    GTest::gtest_main
)
add_test(NAME LoggerTests COMMAND loggerTests)

# TD-430: concurrent first use and re-init (its own binary: needs a process with no logger yet; forks)
if(UNIX)
    add_executable(loggerInitRaceTests logger_init_race_test.cpp ../src/Logger.cpp)
    target_link_libraries(loggerInitRaceTests spdlog::spdlog GTest::gtest_main)
    add_test(NAME LoggerInitRaceTests COMMAND loggerInitRaceTests)
endif()

# IncrementalTrainer tests (Session management, checkpoints, data registry)
add_executable(incrementaltrainerTests 
    incrementaltrainer_test.cpp
    ../src/IncrementalTrainer.cpp
    ../src/ChatbotTrainer.cpp
    ../src/Logger.cpp
    ../src/Config.cpp
    ../src/GenerationSettings.cpp  # TD-254: Config.cpp uses the shared generation limits
)
target_link_libraries(incrementaltrainerTests 
    adai_models
    adai_nlp
    adai_transformer
    adai_attention
    adai_feedforward
    adai_layers
    adai_core
    spdlog::spdlog
    GTest::gtest_main
)
if(HTTPLIB_INCLUDE_DIR)
    target_link_libraries(incrementaltrainerTests adai_metrics_api)
    target_include_directories(incrementaltrainerTests PRIVATE ${HTTPLIB_INCLUDE_DIR})
endif()
# TD-269: the trainer's MNS code (BUILD_MNS_SERVER, from adai_mns) against an in-process mns_server
if(TARGET adai_mns)
    target_link_libraries(incrementaltrainerTests adai_mns)
endif()
add_test(NAME IncrementalTrainerTests COMMAND incrementaltrainerTests)

# TD-566: the LeJEPA world-model pass (moved out of IncrementalTrainingTool.cpp to be testable) against a
# local registry and a tiny world model: a lost GPU, a failed batch, an epoch that trains nothing.
add_executable(lejepaTrainingPassTests
    lejepa_training_pass_test.cpp
    ../src/LeJEPATrainingPass.cpp
    ../src/TrainingPassFiles.cpp
    ../src/IncrementalTrainerArgs.cpp
    ../src/Config.cpp
    ../src/GenerationSettings.cpp
)
target_link_libraries(lejepaTrainingPassTests
    adai_models
    adai_nlp
    adai_transformer
    adai_attention
    adai_feedforward
    adai_layers
    adai_core
    spdlog::spdlog
    GTest::gtest_main
)
add_test(NAME LeJEPATrainingPassTests COMMAND lejepaTrainingPassTests)

# ============================================================================
# Phase 5 Advanced Features Tests
# ============================================================================

# Phase 5 tests (RLHF, LoRA, Quantization, Speculative Decoding)
add_executable(phase5Tests phase5_test.cpp)
target_link_libraries(phase5Tests adai_core GTest::gtest_main)
add_test(NAME Phase5Tests COMMAND phase5Tests)

# Data Pipeline tests retired with src/EfficientBatching.hpp (TD-355, October 11, 2026)

# ChatbotAPI tests (REST API with batch processing)
add_executable(chatbotapiTests chatbotapi_test.cpp)
# nlohmann/json (vendored): the tests parse responses strictly (TD-229).
target_include_directories(chatbotapiTests PRIVATE ${CMAKE_SOURCE_DIR}/external)
target_link_libraries(chatbotapiTests 
    adai_api
    adai_models 
    adai_nlp 
    adai_transformer 
    adai_attention
    adai_feedforward
    adai_layers
    adai_core
    GTest::gtest_main
)
add_test(NAME ChatbotAPITests COMMAND chatbotapiTests)

# ParallelDataLoader (TokenBatchLoader/TokenBatchIterator/ThreadSafeBatchQueue) retired (TD-170)
# -- see TECHNICAL_DEBT.md's resolved archive.



# BatchedInferenceEngine tests (continuous batching, request queuing, stats)
add_executable(batchedinferenceengineTests batchedinferenceengine_test.cpp)
target_link_libraries(batchedinferenceengineTests
    adai_models
    adai_nlp
    adai_transformer
    adai_attention
    adai_feedforward
    adai_layers
    adai_core
    GTest::gtest_main
)
add_test(NAME BatchedInferenceEngineTests COMMAND batchedinferenceengineTests)

# SpeculativeDecoding tests (draft/target pair, acceptance rate, stats)
add_executable(speculativedecodingTests speculativedecoding_test.cpp)
target_link_libraries(speculativedecodingTests
    adai_models
    adai_nlp
    adai_transformer
    adai_attention
    adai_feedforward
    adai_layers
    adai_core
    GTest::gtest_main
)
add_test(NAME SpeculativeDecodingTests COMMAND speculativedecodingTests)

# VocabBuilder tests (file-loading helpers + BPETokenizer build workflow)
add_executable(vocabbuilderTests vocabbuilder_test.cpp)
target_link_libraries(vocabbuilderTests
    adai_nlp
    adai_core
    GTest::gtest_main
)
target_include_directories(vocabbuilderTests PRIVATE ${CMAKE_SOURCE_DIR}/external)  # TD-536
add_test(NAME VocabBuilderTests COMMAND vocabbuilderTests)

# ============================================================================
# Integration Tests
# ============================================================================

# Integration tests - End-to-end workflows
add_executable(integrationTests integration_test.cpp)
target_link_libraries(integrationTests 
    adai_models 
    adai_nlp 
    adai_transformer 
    adai_attention
    adai_feedforward
    adai_layers
    adai_core
    GTest::gtest_main
)
add_test(NAME IntegrationTests COMMAND integrationTests)

# RAG vs BERT Comparison Test
add_executable(ragBertComparisonTests
    rag_bert_comparison_test.cpp
    ../src/RAGInference.cpp   # Include RAG inference implementation
    ../src/DocumentStore.cpp  # Include document store implementation
)
target_link_libraries(ragBertComparisonTests 
    adai_models 
    adai_nlp 
    adai_transformer
    adai_attention
    adai_feedforward
    adai_layers
    adai_core
    GTest::gtest_main
)
add_test(NAME RAGBERTComparisonTests COMMAND ragBertComparisonTests)

# DocumentStore tests (RAG component)
add_executable(documentstoreTests 
    documentstore_test.cpp
    ../src/DocumentStore.cpp  # Include implementation
)
target_link_libraries(documentstoreTests 
    adai_models
    adai_nlp
    adai_transformer
    adai_attention
    adai_feedforward
    adai_layers
    adai_core
    GTest::gtest_main
)
add_test(NAME DocumentStoreTests COMMAND documentstoreTests)

# RAGInference tests (RAG pipeline)
add_executable(raginferenceTests 
    raginference_test.cpp
    ../src/RAGInference.cpp  # Include implementation
    ../src/DocumentStore.cpp  # DocumentStore dependency
)
target_link_libraries(raginferenceTests 
    adai_models
    adai_nlp
    adai_transformer
    adai_attention
    adai_feedforward
    adai_layers
    adai_core
    GTest::gtest_main
)
add_test(NAME RAGInferenceTests COMMAND raginferenceTests)

# BatchProcessor tests (batch processing utilities)
add_executable(batchprocessorTests 
    batchprocessor_test.cpp
)
target_link_libraries(batchprocessorTests 
    adai_core
    GTest::gtest_main
)
add_test(NAME BatchProcessorTests COMMAND batchprocessorTests)

# ============================================================================
# Test Summary
# ============================================================================

# Generation quality metrics tests (BLEU/ROUGE)
add_executable(generationQualityTests generation_quality_test.cpp)
target_include_directories(generationQualityTests PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(generationQualityTests
    adai_core
    GTest::gtest_main
)
add_test(NAME GenerationQualityTests COMMAND generationQualityTests)

# TD-023: Async generation quality scoring tests
add_executable(generationQualityAsyncTests
    generation_quality_async_test.cpp
    ../src/ChatbotTrainer.cpp
)
target_link_libraries(generationQualityAsyncTests
    adai_models
    adai_nlp
    adai_transformer
    adai_attention
    adai_feedforward
    adai_layers
    adai_core
    GTest::gtest_main
)
add_test(NAME GenerationQualityAsyncTests COMMAND generationQualityAsyncTests)

# Batch padding efficiency tests (TrainingMetricsService + pure arithmetic helpers)
add_executable(paddingEfficiencyTests padding_efficiency_test.cpp)
target_include_directories(paddingEfficiencyTests PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(paddingEfficiencyTests
    adai_core
    GTest::gtest_main
)
add_test(NAME PaddingEfficiencyTests COMMAND paddingEfficiencyTests)

# LeJEPA world-model pretraining metrics tests (TD-178)
add_executable(lejepaMetricsTests lejepa_metrics_test.cpp)
target_include_directories(lejepaMetricsTests PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(lejepaMetricsTests
    adai_core
    GTest::gtest_main
)
add_test(NAME LeJEPAMetricsTests COMMAND lejepaMetricsTests)

# TrainingMetricsService resume-state regression tests
add_executable(trainingMetricsServiceResumeTests training_metrics_service_resume_test.cpp)
target_include_directories(trainingMetricsServiceResumeTests PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(trainingMetricsServiceResumeTests
    adai_core
    GTest::gtest_main
)
add_test(NAME TrainingMetricsServiceResumeTests COMMAND trainingMetricsServiceResumeTests)

# TD-018 phase 2: MetricsSessionRegistry tests
add_executable(metricsSessionRegistryTests metrics_session_registry_test.cpp)
target_include_directories(metricsSessionRegistryTests PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(metricsSessionRegistryTests
    adai_core
    GTest::gtest_main
)
add_test(NAME MetricsSessionRegistryTests COMMAND metricsSessionRegistryTests)

# TD-020: Metrics Database Persistence tests
add_executable(metricsDatabaseTests MetricsDatabaseTest.cpp)
target_include_directories(metricsDatabaseTests PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(metricsDatabaseTests
    adai_core
    GTest::gtest_main
)
if(SQLITE3_FOUND)
    target_include_directories(metricsDatabaseTests PRIVATE ${SQLITE3_INCLUDE_DIR})
endif()
add_test(NAME MetricsDatabaseTests COMMAND metricsDatabaseTests)

# TD-042: PostgresMetricsDatabase test coverage, parameterizing the same IMetricsDatabase-level
# behavior MetricsDatabaseTest.cpp covers for SQLite against a real local Postgres instance
# (initdb/pg_ctl'd by the test itself — see postgres_metrics_database_test.cpp). Only buildable
# when ENABLE_POSTGRES_METRICS links PostgresMetricsDatabase.cpp/libpq into adai_core at all
# (PostgreSQL::PostgreSQL and ADAI_ENABLE_POSTGRES flow in transitively via that PUBLIC link, per
# src/CMakeLists.txt — no separate include/link needed here).
if(ENABLE_POSTGRES_METRICS)
    add_executable(postgresMetricsDatabaseTests postgres_metrics_database_test.cpp)
    target_include_directories(postgresMetricsDatabaseTests PRIVATE ${CMAKE_SOURCE_DIR}/src)
    target_link_libraries(postgresMetricsDatabaseTests
        adai_core
        GTest::gtest_main
    )
    add_test(NAME PostgresMetricsDatabaseTests COMMAND postgresMetricsDatabaseTests)
    # Real initdb + 17 CREATE DATABASE/DROP DATABASE round trips is slower than the in-process
    # SQLite suite; keep it well under the blanket 1200s but give it real headroom.
    set_tests_properties(PostgresMetricsDatabaseTests PROPERTIES TIMEOUT 300)
endif()

# Daemon admin config persistence (metrics_api_server / mns_server / registry_server)
add_executable(daemonConfigStoreTests daemonconfigstore_test.cpp)
target_include_directories(daemonConfigStoreTests PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(daemonConfigStoreTests
    adai_core
    GTest::gtest_main
)
if(SQLITE3_FOUND)
    target_include_directories(daemonConfigStoreTests PRIVATE ${SQLITE3_INCLUDE_DIR})
endif()
add_test(NAME DaemonConfigStoreTests COMMAND daemonConfigStoreTests)

# TD-308: run/session counters (registry_server session/next, LocalTransport::next_session)
add_executable(sessionCounterStoreTests sessioncounterstore_test.cpp)
target_include_directories(sessionCounterStoreTests PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(sessionCounterStoreTests
    adai_core
    GTest::gtest_main
)
if(SQLITE3_FOUND)
    target_include_directories(sessionCounterStoreTests PRIVATE ${SQLITE3_INCLUDE_DIR})
endif()
add_test(NAME SessionCounterStoreTests COMMAND sessionCounterStoreTests)

# Native Parquet -> JSONL reader (replaces the Python pandas/pyarrow subprocess)
add_executable(parquetReaderTests parquet_reader_test.cpp)
target_include_directories(parquetReaderTests PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/external)
target_link_libraries(parquetReaderTests
    adai_core
    GTest::gtest_main
)
add_test(NAME ParquetReaderTests COMMAND parquetReaderTests)

# TD-021: IncrementalTrainer × Metrics Service Decoupling tests
add_executable(incrementalTrainerDecouplingTests
    incremental_trainer_registry_test.cpp
    ../src/IncrementalTrainer.cpp
    ../src/ChatbotTrainer.cpp
    ../src/Logger.cpp
    ../src/Config.cpp
    ../src/GenerationSettings.cpp  # TD-254: Config.cpp uses the shared generation limits
)
target_link_libraries(incrementalTrainerDecouplingTests
    adai_models
    adai_nlp
    adai_transformer
    adai_attention
    adai_feedforward
    adai_layers
    adai_core
    spdlog::spdlog
    GTest::gtest_main
)
if(HTTPLIB_INCLUDE_DIR)
    target_compile_definitions(incrementalTrainerDecouplingTests PRIVATE BUILD_METRICS_API_SERVER)
    target_link_libraries(incrementalTrainerDecouplingTests adai_metrics_api)
    target_include_directories(incrementalTrainerDecouplingTests PRIVATE ${HTTPLIB_INCLUDE_DIR})
endif()
add_test(NAME IncrementalTrainerDecouplingTests COMMAND incrementalTrainerDecouplingTests)

# TD-021: MetricsPushClient unit tests
add_executable(metricsPushClientTests
    metrics_push_client_test.cpp
)
target_include_directories(metricsPushClientTests PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(metricsPushClientTests
    adai_core
    GTest::gtest_main
)
if(HTTPLIB_INCLUDE_DIR)
    target_compile_definitions(metricsPushClientTests PRIVATE BUILD_METRICS_API_SERVER)
    target_include_directories(metricsPushClientTests PRIVATE ${HTTPLIB_INCLUDE_DIR})
endif()
add_test(NAME MetricsPushClientTests COMMAND metricsPushClientTests)

# TD-526/TD-550: BrowserWriteGuard (shared refusal of browser-originated writes)
if(HTTPLIB_INCLUDE_DIR)
    add_executable(browserWriteGuardTests browser_write_guard_test.cpp)
    target_include_directories(browserWriteGuardTests PRIVATE ${HTTPLIB_INCLUDE_DIR})
    target_link_libraries(browserWriteGuardTests adai_core GTest::gtest_main pthread)
    add_test(NAME BrowserWriteGuardTests COMMAND browserWriteGuardTests)
endif()

# TD-551: HttpListenSocket (exclusive listening ports for every httplib daemon)
if(HTTPLIB_INCLUDE_DIR)
    add_executable(httpListenSocketTests http_listen_socket_test.cpp)
    target_include_directories(httpListenSocketTests PRIVATE ${HTTPLIB_INCLUDE_DIR})
    target_link_libraries(httpListenSocketTests GTest::gtest_main pthread)
    add_test(NAME HttpListenSocketTests COMMAND httpListenSocketTests)
endif()

# TD-018 phase 3: TrainingMetricsAPI session routing + compatibility aliases
if(TARGET adai_metrics_api)
    add_executable(trainingMetricsApiRoutesTests training_metrics_api_routes_test.cpp)
    target_include_directories(trainingMetricsApiRoutesTests PRIVATE ${CMAKE_SOURCE_DIR}/src)
    target_link_libraries(trainingMetricsApiRoutesTests
        adai_metrics_api
        adai_core
        GTest::gtest_main
    )
    if(HTTPLIB_INCLUDE_DIR)
        target_include_directories(trainingMetricsApiRoutesTests PRIVATE ${HTTPLIB_INCLUDE_DIR})
    endif()
    # TD-443: strict JSON validation of responses.
    target_include_directories(trainingMetricsApiRoutesTests PRIVATE ${CMAKE_SOURCE_DIR}/external)
    add_test(NAME TrainingMetricsAPIRoutesTests COMMAND trainingMetricsApiRoutesTests)

    # Live-server integration tests — connect to a running metrics_api_server.
    # Override target with: METRICS_SERVER_HOST=<host> METRICS_SERVER_PORT=<port>
    # Tests are skipped automatically when the server is unreachable.
    add_executable(trainingMetricsApiLiveTests training_metrics_api_live_test.cpp)
    target_include_directories(trainingMetricsApiLiveTests PRIVATE ${CMAKE_SOURCE_DIR}/src)
    target_link_libraries(trainingMetricsApiLiveTests
        adai_core
        GTest::gtest_main
    )
    if(HTTPLIB_INCLUDE_DIR)
        target_include_directories(trainingMetricsApiLiveTests PRIVATE ${HTTPLIB_INCLUDE_DIR})
    endif()
    add_test(NAME TrainingMetricsAPILiveTests COMMAND trainingMetricsApiLiveTests)

    # Live-server integration tests for registry_server (TD-028 Phase 9).
    # Override target with: REGISTRY_SERVER_HOST=<host> REGISTRY_SERVER_PORT=<port>
    # Tests are skipped automatically when the server is unreachable.
    add_executable(datasetRegistryLiveTests dataset_registry_live_test.cpp)
    target_include_directories(datasetRegistryLiveTests PRIVATE ${CMAKE_SOURCE_DIR}/src)
    target_link_libraries(datasetRegistryLiveTests
        adai_core
        GTest::gtest_main
    )
    if(HTTPLIB_INCLUDE_DIR)
        target_include_directories(datasetRegistryLiveTests PRIVATE ${HTTPLIB_INCLUDE_DIR})
    endif()
    add_test(NAME DatasetRegistryLiveTests COMMAND datasetRegistryLiveTests)
endif()

# TD-040: permanent regression test for the FTP-token path-confinement fix.
# Unlike datasetRegistryLiveTests above (connects to an externally-managed
# instance, skips if unreachable), this spawns its own registry_server
# subprocess with a --data-dir it fully controls, so it runs unattended in
# any environment and can deliberately construct an out-of-tree pending
# entry. Needs the actual registry_server executable (not just adai_core) —
# gated on that target existing, independent of the adai_metrics_api block
# above.
# TD-246: chatbot_api_server refuses to serve an untrained model. Spawns the real binary.
if(TARGET chatbot_api_server AND HTTPLIB_INCLUDE_DIR)
    add_executable(chatbotApiServerStartupTests chatbot_api_server_startup_test.cpp)
    target_include_directories(chatbotApiServerStartupTests PRIVATE
        ${CMAKE_SOURCE_DIR}/src ${HTTPLIB_INCLUDE_DIR})
    target_compile_definitions(chatbotApiServerStartupTests PRIVATE
        CHATBOT_API_SERVER_BINARY_PATH="$<TARGET_FILE:chatbot_api_server>")
    target_link_libraries(chatbotApiServerStartupTests adai_lejepa adai_nlp adai_core pthread GTest::gtest_main)  # TD-250: adai_lejepa
    add_dependencies(chatbotApiServerStartupTests chatbot_api_server)
    add_test(NAME ChatbotApiServerStartupTests COMMAND chatbotApiServerStartupTests)
endif()

# TD-283: SIGHUP doesn't terminate the daemons; TD-288: they refuse an invalid config. Spawns the real binaries.
if(TARGET metrics_api_server AND TARGET mns_server AND TARGET registry_server AND TARGET trainer_service AND TARGET incremental_trainer AND HTTPLIB_INCLUDE_DIR)
    add_executable(sighupTests sighup_test.cpp)
    target_include_directories(sighupTests PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/external)
    target_compile_definitions(sighupTests PRIVATE
        METRICS_API_SERVER_BINARY_PATH="$<TARGET_FILE:metrics_api_server>"
        MNS_SERVER_BINARY_PATH="$<TARGET_FILE:mns_server>"
        REGISTRY_SERVER_BINARY_PATH="$<TARGET_FILE:registry_server>"
        TRAINER_SERVICE_BINARY_PATH="$<TARGET_FILE:trainer_service>"
        INCREMENTAL_TRAINER_BINARY_PATH="$<TARGET_FILE:incremental_trainer>")
    target_link_libraries(sighupTests adai_core adai_nlp pthread GTest::gtest_main)  # TD-403: adai_nlp for a vocab
    add_dependencies(sighupTests metrics_api_server mns_server registry_server trainer_service incremental_trainer)
    add_test(NAME SighupTests COMMAND sighupTests)
endif()

# TD-411: `incremental_trainer retrain` downloads every file from a remote registry_server over FTP.
# Spawns both real binaries.
if(TARGET registry_server AND TARGET incremental_trainer AND HTTPLIB_INCLUDE_DIR)
    add_executable(retrainRemoteTests retrain_remote_test.cpp)
    target_include_directories(retrainRemoteTests PRIVATE ${CMAKE_SOURCE_DIR}/src ${HTTPLIB_INCLUDE_DIR})
    target_compile_definitions(retrainRemoteTests PRIVATE
        REGISTRY_SERVER_BINARY_PATH="$<TARGET_FILE:registry_server>"
        INCREMENTAL_TRAINER_BINARY_PATH="$<TARGET_FILE:incremental_trainer>")
    target_link_libraries(retrainRemoteTests pthread GTest::gtest_main)
    add_dependencies(retrainRemoteTests registry_server incremental_trainer)
    add_test(NAME RetrainRemoteTests COMMAND retrainRemoteTests)
endif()

if(TARGET registry_server AND HTTPLIB_INCLUDE_DIR)
    add_executable(registryFtpConfinementTests registry_ftp_confinement_test.cpp)
    target_include_directories(registryFtpConfinementTests PRIVATE
        ${CMAKE_SOURCE_DIR}/src ${HTTPLIB_INCLUDE_DIR})
    target_compile_definitions(registryFtpConfinementTests PRIVATE
        REGISTRY_SERVER_BINARY_PATH="$<TARGET_FILE:registry_server>"
        # TD-327: runs the real dataset_manager against the spawned server.
        DATASET_MANAGER_BINARY_PATH="$<TARGET_FILE:dataset_manager>")
    target_link_libraries(registryFtpConfinementTests
        adai_core
        pthread
        GTest::gtest_main
    )
    add_dependencies(registryFtpConfinementTests registry_server dataset_manager)
    add_test(NAME RegistryFtpConfinementTests COMMAND registryFtpConfinementTests)
endif()

# TD-331: the real dataset_manager's commands, locally and against a registry_server it starts.
if(TARGET registry_server AND TARGET dataset_manager AND HTTPLIB_INCLUDE_DIR)
    add_executable(datasetManagerCliTests dataset_manager_cli_test.cpp)
    target_include_directories(datasetManagerCliTests PRIVATE ${CMAKE_SOURCE_DIR}/src ${HTTPLIB_INCLUDE_DIR})
    target_compile_definitions(datasetManagerCliTests PRIVATE
        REGISTRY_SERVER_BINARY_PATH="$<TARGET_FILE:registry_server>"
        DATASET_MANAGER_BINARY_PATH="$<TARGET_FILE:dataset_manager>")
    target_link_libraries(datasetManagerCliTests adai_core pthread GTest::gtest_main)
    add_dependencies(datasetManagerCliTests registry_server dataset_manager)
    add_test(NAME DatasetManagerCliTests COMMAND datasetManagerCliTests)
endif()

# Model Name Service live-server integration tests.
# Override target with: MNS_SERVER_HOST=<host> MNS_SERVER_PORT=<port>
# Tests auto-skip when mns_server is unreachable.
if(TARGET adai_mns)
    # TD-463: start() refuses a database it can't use
    add_executable(modelNameServiceStartTests model_name_service_start_test.cpp)
    target_include_directories(modelNameServiceStartTests PRIVATE ${CMAKE_SOURCE_DIR}/src)
    target_link_libraries(modelNameServiceStartTests adai_mns adai_core GTest::gtest_main)
    add_test(NAME ModelNameServiceStartTests COMMAND modelNameServiceStartTests)

    # TD-269: progress.global_step, kept across a restart and added to an older models.db
    if(HTTPLIB_INCLUDE_DIR)
        add_executable(mnsProgressTests mns_progress_test.cpp)
        target_include_directories(mnsProgressTests PRIVATE ${CMAKE_SOURCE_DIR}/src
                                   ${CMAKE_SOURCE_DIR}/external ${HTTPLIB_INCLUDE_DIR})
        target_link_libraries(mnsProgressTests adai_mns adai_core GTest::gtest_main)
        add_test(NAME MnsProgressTests COMMAND mnsProgressTests)
    endif()

    add_executable(mnsLiveTests model_name_service_live_test.cpp)
    target_include_directories(mnsLiveTests PRIVATE ${CMAKE_SOURCE_DIR}/src
                               ${CMAKE_SOURCE_DIR}/external)
    target_link_libraries(mnsLiveTests
        adai_core
        GTest::gtest_main
    )
    if(HTTPLIB_INCLUDE_DIR)
        target_include_directories(mnsLiveTests PRIVATE ${HTTPLIB_INCLUDE_DIR})
    endif()
    add_test(NAME MNSLiveTests COMMAND mnsLiveTests)

    # MNS Manager GUI unit + integration tests.
    # Part 1 (json helpers, URL parser) always runs; Part 2 auto-skips without a server.
    if(HTTPLIB_INCLUDE_DIR)
        add_executable(mnsManagerGuiTests mns_manager_gui_test.cpp)
        target_include_directories(mnsManagerGuiTests PRIVATE
            ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/external ${HTTPLIB_INCLUDE_DIR})
        target_link_libraries(mnsManagerGuiTests
            adai_core
            GTest::gtest_main
        )
        add_test(NAME MnsManagerGuiTests COMMAND mnsManagerGuiTests)
    endif()

    # ModelNameClient unit tests — spins up a real httplib::Server standing in
    # for mns_server and verifies both request construction and response parsing.
    add_executable(modelnameclientTests modelnameclient_test.cpp)
    target_include_directories(modelnameclientTests PRIVATE ${CMAKE_SOURCE_DIR}/src)
    target_link_libraries(modelnameclientTests
        adai_mns
        adai_core
        GTest::gtest_main
    )
    if(HTTPLIB_INCLUDE_DIR)
        target_include_directories(modelnameclientTests PRIVATE ${HTTPLIB_INCLUDE_DIR})
    endif()
    add_test(NAME ModelNameClientTests COMMAND modelnameclientTests)
endif()

# TD-035: mns_server's argv parsing / config-precedence resolution, extracted into
# MnsServerArgs.{hpp,cpp} so it's testable without a real ModelNameService/HTTP server (that
# server-lifecycle behavior is already covered live by MNSLiveTests). No httplib dependency —
# unlike the MNS tests above, this doesn't need to be gated on HTTPLIB_INCLUDE_DIR.
add_executable(mnsServerArgsTests mns_server_args_test.cpp ${CMAKE_SOURCE_DIR}/src/MnsServerArgs.cpp
    ${CMAKE_SOURCE_DIR}/src/Config.cpp  # TD-456: the strict number/boolean parsers
    ${CMAKE_SOURCE_DIR}/src/GenerationSettings.cpp  # TD-254: Config.cpp uses the shared generation limits
    ${CMAKE_SOURCE_DIR}/src/Logger.cpp)
target_include_directories(mnsServerArgsTests PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(mnsServerArgsTests
    spdlog::spdlog
    GTest::gtest_main
)
add_test(NAME MnsServerArgsTests COMMAND mnsServerArgsTests)

# TD-035: mns_cli's per-command argument parsing / JSON-body construction, extracted into
# MnsCliCommands.{hpp,cpp} so it's testable without a real mns_server to talk to. No httplib
# dependency (that stays in MnsCliTool.cpp's own send/http_* functions, untouched here).
add_executable(mnsCliCommandsTests mns_cli_commands_test.cpp ${CMAKE_SOURCE_DIR}/src/MnsCliCommands.cpp
    ${CMAKE_SOURCE_DIR}/src/Config.cpp  # TD-448: the strict number parsers
    ${CMAKE_SOURCE_DIR}/src/GenerationSettings.cpp  # TD-254: Config.cpp uses the shared generation limits
    ${CMAKE_SOURCE_DIR}/src/Logger.cpp)
target_include_directories(mnsCliCommandsTests PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(mnsCliCommandsTests
    spdlog::spdlog
    GTest::gtest_main
)
if(TARGET mns_cli)  # TD-448: one test runs the real binary
    target_compile_definitions(mnsCliCommandsTests PRIVATE MNS_CLI_BINARY_PATH="$<TARGET_FILE:mns_cli>")
    add_dependencies(mnsCliCommandsTests mns_cli)
    # TD-451: mns_cli speaks https:// when adai_core has libcurl (ADAI_METRICS_PUSH_CURL).
    target_compile_definitions(mnsCliCommandsTests PRIVATE
        $<$<IN_LIST:ADAI_METRICS_PUSH_CURL,$<TARGET_PROPERTY:adai_core,INTERFACE_COMPILE_DEFINITIONS>>:ADAI_METRICS_PUSH_CURL>)
endif()
add_test(NAME MnsCliCommandsTests COMMAND mnsCliCommandsTests)

# TD-035: dataset_manager's per-command argument parsing, extracted into
# DatasetManagerArgs.{hpp,cpp} so it's testable without a real DatasetRegistry/DataFetcher (real
# file I/O and network downloads) — DatasetRegistry's own behavior is already covered by
# DatasetRegistryTests/DatasetRegistryLiveTests.
add_executable(datasetManagerArgsTests dataset_manager_args_test.cpp
    ${CMAKE_SOURCE_DIR}/src/DatasetManagerArgs.cpp
    ${CMAKE_SOURCE_DIR}/src/Config.cpp  # TD-321: parse_strict_int() for --count
    ${CMAKE_SOURCE_DIR}/src/GenerationSettings.cpp  # TD-254: Config.cpp uses the shared generation limits
    ${CMAKE_SOURCE_DIR}/src/Logger.cpp)
target_include_directories(datasetManagerArgsTests PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(datasetManagerArgsTests
    spdlog::spdlog
    GTest::gtest_main
)
add_test(NAME DatasetManagerArgsTests COMMAND datasetManagerArgsTests)

# TD-035: chatbot_api_server's argv parsing / required-config validation, extracted into
# ChatbotApiServerArgs.{hpp,cpp} so it's testable without a real tokenizer/model/HTTP server
# (ChatbotAPI's own request-handling is already covered by chatbotapiTests).
add_executable(chatbotApiServerArgsTests chatbot_api_server_args_test.cpp
    ${CMAKE_SOURCE_DIR}/src/ChatbotApiServerArgs.cpp
    ${CMAKE_SOURCE_DIR}/src/Config.cpp  # TD-240: the strict number parsers
    ${CMAKE_SOURCE_DIR}/src/GenerationSettings.cpp  # TD-254: Config.cpp uses the shared generation limits
    ${CMAKE_SOURCE_DIR}/src/Logger.cpp)
target_include_directories(chatbotApiServerArgsTests PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(chatbotApiServerArgsTests
    spdlog::spdlog
    GTest::gtest_main
)
add_test(NAME ChatbotApiServerArgsTests COMMAND chatbotApiServerArgsTests)

# TD-035: metrics_api_server's config-precedence resolution / argv parsing, extracted into
# MetricsApiServerArgs.{hpp,cpp} so it's testable without a real MetricsSessionRegistry/HTTP
# server (TrainingMetricsAPI's own request-handling is already covered by
# TrainingMetricsAPIRoutesTests/TrainingMetricsAPILiveTests).
add_executable(metricsApiServerArgsTests metrics_api_server_args_test.cpp
    ${CMAKE_SOURCE_DIR}/src/MetricsApiServerArgs.cpp
    ${CMAKE_SOURCE_DIR}/src/Config.cpp  # TD-438: the strict number parsers
    ${CMAKE_SOURCE_DIR}/src/GenerationSettings.cpp  # TD-254: Config.cpp uses the shared generation limits
    ${CMAKE_SOURCE_DIR}/src/Logger.cpp)
target_include_directories(metricsApiServerArgsTests PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(metricsApiServerArgsTests
    spdlog::spdlog
    GTest::gtest_main
)
add_test(NAME MetricsApiServerArgsTests COMMAND metricsApiServerArgsTests)

# TD-035: incremental_trainer's global argv parsing + a few small pure helpers, extracted into
# IncrementalTrainerArgs.{hpp,cpp} so they're testable without a real IncrementalTrainer (real
# training, forking, GPU init) — IncrementalTrainer itself is already covered by
# IncrementalTrainerTests/IncrementalTrainerBackgroundTests/IncrementalTrainerControlTests/
# TrainerControlStateTests/TrainerAdminAPITests.
add_executable(incrementalTrainerArgsTests incremental_trainer_args_test.cpp
    ${CMAKE_SOURCE_DIR}/src/IncrementalTrainerArgs.cpp
    ${CMAKE_SOURCE_DIR}/src/Config.cpp  # TD-401: the strict number parser
    ${CMAKE_SOURCE_DIR}/src/GenerationSettings.cpp  # TD-254: Config.cpp uses the shared generation limits
    ${CMAKE_SOURCE_DIR}/src/Logger.cpp)
target_include_directories(incrementalTrainerArgsTests PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(incrementalTrainerArgsTests
    spdlog::spdlog
    GTest::gtest_main
)
add_test(NAME IncrementalTrainerArgsTests COMMAND incrementalTrainerArgsTests)

# TD-035 (narrower scope, per the item's own note): registry_server's argv parsing /
# config-precedence resolution, extracted into RegistryServerArgs.{hpp,cpp} so that piece is
# testable without a real HTTP server. The request handlers themselves are already covered live
# by DatasetRegistryLiveTests/TrainerAdminAPITests/RegistryFtpConfinementTests.
add_executable(registryServerArgsTests registry_server_args_test.cpp
    ${CMAKE_SOURCE_DIR}/src/RegistryServerArgs.cpp
    ${CMAKE_SOURCE_DIR}/src/Config.cpp  # TD-488: the strict number/boolean parsers
    ${CMAKE_SOURCE_DIR}/src/GenerationSettings.cpp  # TD-254: Config.cpp uses the shared generation limits
    ${CMAKE_SOURCE_DIR}/src/Logger.cpp)
# TD-306: parse_registry_admin_config() uses the vendored nlohmann/json.
target_include_directories(registryServerArgsTests PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/external)
target_link_libraries(registryServerArgsTests
    spdlog::spdlog
    GTest::gtest_main
)
add_test(NAME RegistryServerArgsTests COMMAND registryServerArgsTests)

# TD-017: Adaptive gradient clipping tests (TrainingMetricsService)
add_executable(adaptiveClippingTests adaptive_clipping_test.cpp)
target_include_directories(adaptiveClippingTests PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(adaptiveClippingTests
    adai_core
    GTest::gtest_main
)
add_test(NAME AdaptiveClippingTests COMMAND adaptiveClippingTests)

# HuggingFace SafeTensors import/export tests
add_executable(modelSerializerTests model_serializer_test.cpp)
target_include_directories(modelSerializerTests PRIVATE
    ${CMAKE_SOURCE_DIR}/src
    ${CMAKE_SOURCE_DIR}/external
)
target_link_libraries(modelSerializerTests
    adai_models
    adai_nlp
    adai_transformer
    adai_attention
    adai_feedforward
    adai_layers
    adai_core
    GTest::gtest_main
)
add_test(NAME ModelSerializerTests COMMAND modelSerializerTests)

# TD-019: Stale metrics detection tests (TrainingMetricsService staleness logic)
add_executable(staleDetectionTests stale_detection_test.cpp)
target_include_directories(staleDetectionTests PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(staleDetectionTests
    adai_core
    GTest::gtest_main
)
add_test(NAME StaleDetectionTests COMMAND staleDetectionTests)

# TD-025: IncrementalTrainer Background Launch with PID Message
add_executable(incrementalTrainerBackgroundTests
    incremental_trainer_background_test.cpp
)
target_include_directories(incrementalTrainerBackgroundTests PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(incrementalTrainerBackgroundTests
    GTest::gtest_main
)
add_test(NAME IncrementalTrainerBackgroundTests COMMAND incrementalTrainerBackgroundTests)

# TD-495: atomic file replacement
add_executable(atomicFileTests atomicfile_test.cpp)
target_link_libraries(atomicFileTests adai_core GTest::gtest_main)
add_test(NAME AtomicFileTests COMMAND atomicFileTests)

# TD-028 Phase 8: LocalTransport unit tests
add_executable(registryTransportTests registry_transport_test.cpp)
target_link_libraries(registryTransportTests
    adai_core
    GTest::gtest_main
)
add_test(NAME RegistryTransportTests COMMAND registryTransportTests)

# TD-028 Phase 9: LocalTransport acquire/release/commit_trained tests
add_executable(registryTransportPhase9Tests RegistryTransportTests.cpp)
target_link_libraries(registryTransportPhase9Tests
    adai_core
    GTest::gtest_main
)
add_test(NAME RegistryTransportPhase9Tests COMMAND registryTransportPhase9Tests)

# TD-498: RemoteTransport against a stub registry_server (segments, streamed upload, refused URLs)
if(HTTPLIB_INCLUDE_DIR AND BUILD_METRICS_API_SERVER)
    add_executable(remoteTransportTests remote_transport_test.cpp)
    target_include_directories(remoteTransportTests PRIVATE ${HTTPLIB_INCLUDE_DIR})
    target_link_libraries(remoteTransportTests adai_core GTest::gtest_main)
    add_test(NAME RemoteTransportTests COMMAND remoteTransportTests)
endif()

# TD-028 Phase 10: DatasetRegistry unit tests
add_executable(datasetRegistryTests DatasetRegistryTests.cpp)
target_link_libraries(datasetRegistryTests
    adai_core
    GTest::gtest_main
)
add_test(NAME DatasetRegistryTests COMMAND datasetRegistryTests)

# TD-028 Phase 10: DataFetcher unit tests (offline only)
add_executable(dataFetcherTests DataFetcherTests.cpp)
target_link_libraries(dataFetcherTests
    adai_core
    GTest::gtest_main
)
# TD-313: a local httplib::Server stands in for HuggingFace's datasets-server.
if(HTTPLIB_INCLUDE_DIR)
    target_include_directories(dataFetcherTests PRIVATE ${HTTPLIB_INCLUDE_DIR})
endif()
add_test(NAME DataFetcherTests COMMAND dataFetcherTests)

# TD-312: adai::http_download() (libcurl, no shell) against a local httplib::Server.
if(HTTPLIB_INCLUDE_DIR)
    add_executable(httpDownloadTests http_download_test.cpp)
    target_include_directories(httpDownloadTests PRIVATE ${CMAKE_SOURCE_DIR}/src ${HTTPLIB_INCLUDE_DIR})
    target_link_libraries(httpDownloadTests adai_core GTest::gtest_main)
    add_test(NAME HttpDownloadTests COMMAND httpDownloadTests)
endif()

# TrainingSampleMeta unit tests (SampleMeta, sample_to_jsonl, parse_jsonl_sample)
add_executable(trainingSampleMetaTests training_sample_meta_test.cpp)
target_include_directories(trainingSampleMetaTests PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(trainingSampleMetaTests GTest::gtest_main)
add_test(NAME TrainingSampleMetaTests COMMAND trainingSampleMetaTests)

# TD-028 Phase 10 (FTP transport): FtpDataServer unit tests
# Tests TokenStore, ftp_detail helpers, issue_token, AcquireResponse.
# Does NOT start the FTP server (no network/port binding).
# Phase 3: BUILD_FTPS enabled when OpenSSL is found so HMAC and rate-limit
# tests exercise the real crypto path.
find_package(OpenSSL QUIET)
add_executable(ftpDataServerTests FtpDataServerTests.cpp)
target_link_libraries(ftpDataServerTests
    adai_core
    GTest::gtest_main
)
if(OPENSSL_FOUND)
    target_compile_definitions(ftpDataServerTests PRIVATE BUILD_FTPS)
    target_link_libraries(ftpDataServerTests OpenSSL::SSL OpenSSL::Crypto)
    message(STATUS "FtpDataServerTests: BUILD_FTPS enabled (OpenSSL found)")
endif()
add_test(NAME FtpDataServerTests COMMAND ftpDataServerTests)

# TD-476: PortableSocket over real socket pairs
add_executable(portableSocketTests portable_socket_test.cpp)
target_link_libraries(portableSocketTests GTest::gtest_main)
add_test(NAME PortableSocketTests COMMAND portableSocketTests)

# TD-233: OS CSPRNG helper.
add_executable(securerandomTests securerandom_test.cpp)
target_link_libraries(securerandomTests adai_core GTest::gtest_main)
add_test(NAME SecureRandomTests COMMAND securerandomTests)

# TD-028 Phase 10 (FTP transport): DataTransport unit tests
# Compiled WITHOUT BUILD_FTP_TRANSPORT to exercise the stub implementations.
# Also validates FileToken and AcquireResponse struct defaults.
add_executable(dataTransportTests DataTransportTests.cpp)
target_link_libraries(dataTransportTests
    adai_core
    GTest::gtest_main
)
add_test(NAME DataTransportTests COMMAND dataTransportTests)

# TD-028 Phase 2 (FTP transport): DataTransport unit tests WITH libcurl.
# Tests Condition B (skip re-download for complete files), parallel fetch_all
# result ordering, and error propagation — all without a running FTP server.
# find_package result is cached so this is a no-op if src/CMakeLists already ran it.
find_package(CURL QUIET)
if(ENABLE_FTP_TRANSPORT AND CURL_FOUND)
    add_executable(dataTransportFtpTests DataTransportFtpTests.cpp)
    target_compile_definitions(dataTransportFtpTests PRIVATE BUILD_FTP_TRANSPORT)
    target_link_libraries(dataTransportFtpTests
        adai_core
        CURL::libcurl
        GTest::gtest_main
    )
    add_test(NAME DataTransportFtpTests COMMAND dataTransportFtpTests)
endif()

# TD-572: resolve_pass_files()/cleanup_downloads() (TrainingPassFiles.cpp), the download step every training
# pass shares, against a real FtpDataServer (plain FTP) on loopback.
if(ENABLE_FTP_TRANSPORT AND CURL_FOUND)
    add_executable(trainingPassFilesTests training_pass_files_test.cpp ../src/TrainingPassFiles.cpp)
    target_compile_definitions(trainingPassFilesTests PRIVATE BUILD_FTP_TRANSPORT)
    target_include_directories(trainingPassFilesTests PRIVATE ${CMAKE_SOURCE_DIR}/src)
    target_link_libraries(trainingPassFilesTests
        adai_core
        CURL::libcurl
        GTest::gtest_main
    )
    add_test(NAME TrainingPassFilesTests COMMAND trainingPassFilesTests)
endif()

# TD-339: FTPS server authentication, end to end — a real FtpDataServer (BUILD_FTPS) serving a
# real DataTransport (libcurl, BUILD_FTP_TRANSPORT) on loopback.
if(ENABLE_FTP_TRANSPORT AND CURL_FOUND AND OPENSSL_FOUND)
    add_executable(dataTransportFtpsTests DataTransportFtpsTests.cpp)
    target_compile_definitions(dataTransportFtpsTests PRIVATE BUILD_FTP_TRANSPORT BUILD_FTPS)
    target_link_libraries(dataTransportFtpsTests
        adai_core
        CURL::libcurl
        OpenSSL::SSL
        OpenSSL::Crypto
        GTest::gtest_main
    )
    add_test(NAME DataTransportFtpsTests COMMAND dataTransportFtpsTests)
endif()

# TD-028 Phase 2 (startup sweep): startup_sweep() unit tests.
# Tests all four cleanup conditions (A, D, G, B/C) using a real
# DatasetRegistry backed by a temp directory — no FTP server needed.
add_executable(startupSweepTests StartupSweepTests.cpp)
target_link_libraries(startupSweepTests
    adai_core
    GTest::gtest_main
)
add_test(NAME StartupSweepTests COMMAND startupSweepTests)

# TD-003 GPU-native kernel tests (activation_saturation_ratio/attention_entropy
# GPU-path fix + CUDA TD-003 port). Only meaningful — and only compilable —
# when a GPU backend is configured; adai_gpu doesn't exist otherwise.
if(ENABLE_GPU OR ENABLE_SYCL)
    add_executable(matrixgpuTd003Tests matrixgpu_td003_test.cpp)
    target_link_libraries(matrixgpuTd003Tests adai_core adai_gpu GTest::gtest_main)  # adai_core: Activation (TD-216)
    add_test(NAME MatrixGPUTD003Tests COMMAND matrixgpuTd003Tests)
endif()

# TD-394: every matrix_*_gpu kernel against a double-precision CPU reference. Skips without a device;
# a SYCL build runs it on the oneAPI CPU device with ADAI_SYCL_ALLOW_CPU_DEVICE=1 (build/sycl-cpudev).
if(ENABLE_GPU OR ENABLE_SYCL)
    add_executable(gpuKernelReferenceTests gpu_kernel_reference_test.cpp)
    target_link_libraries(gpuKernelReferenceTests adai_core adai_gpu GTest::gtest_main)
    add_test(NAME GPUKernelReferenceTests COMMAND gpuKernelReferenceTests)
endif()

# TD-391: no SYCL types, so every build runs it.
add_executable(deviceSelectionTests device_selection_test.cpp)
target_link_libraries(deviceSelectionTests GTest::gtest_main)
add_test(NAME DeviceSelectionTests COMMAND deviceSelectionTests)

# TD-574: GPU reset diagnostics. A GPU build has GPUDebugSync.cpp in adai_gpu (through adai_core)
# and also checks the host kernel versions against the device; other builds compile it directly.
if(ENABLE_GPU OR ENABLE_SYCL)
    add_executable(gpuDebugSyncTests gpu_debug_sync_test.cpp)
    target_link_libraries(gpuDebugSyncTests adai_core GTest::gtest_main GTest::gmock)
else()
    add_executable(gpuDebugSyncTests gpu_debug_sync_test.cpp ${CMAKE_SOURCE_DIR}/src/gpu/GPUDebugSync.cpp)
    target_link_libraries(gpuDebugSyncTests GTest::gtest_main GTest::gmock)
endif()
add_test(NAME GPUDebugSyncTests COMMAND gpuDebugSyncTests)

# TD-041: GPUManager/GPUMemory tests. Two files, not one, because
# GPUUtils.hpp compiles to genuinely different code depending on
# ADAI_ENABLE_GPU — a real device backend (CUDA or SYCL, sharing an identical
# public interface, so one file covers both, same convention as
# matrixgpuTd003Tests above) vs. the CPU-only stub class that exists only when
# neither is set.
# TD-468: the device-resident optimizer. Skips without a GPU; a SYCL build can run it on the
# oneAPI CPU device with ADAI_SYCL_ALLOW_CPU_DEVICE=1 (TD-394).
if(ENABLE_GPU OR ENABLE_SYCL)
    add_executable(gpuOptimizerTests gpu_optimizer_test.cpp)
    target_link_libraries(gpuOptimizerTests adai_models GTest::gtest_main)
    add_test(NAME GPUOptimizerTests COMMAND gpuOptimizerTests)
endif()

if(ENABLE_GPU OR ENABLE_SYCL)
    add_executable(gpuutilsTests gpuutils_test.cpp)
    target_link_libraries(gpuutilsTests adai_gpu GTest::gtest_main)
    add_test(NAME GPUUtilsTests COMMAND gpuutilsTests)
endif()

# Only when GPU support is off: ADAI_ENABLE_GPU is set via a top-level
# add_compile_definitions() (see CMakeLists.txt) whenever ENABLE_GPU/
# ENABLE_SYCL is configured, applying to every target project-wide — so this
# stub-path test would silently compile and exercise the *real* backend
# instead of the CPU-only stub if built alongside those presets. Header-only
# and self-contained either way — no adai_gpu link needed.
if(NOT (ENABLE_GPU OR ENABLE_SYCL))
    add_executable(gpuutilsStubTests gpuutils_stub_test.cpp)
    target_link_libraries(gpuutilsStubTests GTest::gtest_main)
    add_test(NAME GPUUtilsStubTests COMMAND gpuutilsStubTests)
endif()

# ============================================================================
# Trainer admin control daemon (`incremental_trainer serve`) tests
# ============================================================================

# TrainerControlState — header-only, but its log ring buffer mirrors every entry
# through adai::Logger (see TrainerControlState::log()), so it now needs adai_core
# (Logger.cpp) + spdlog to link, unlike before that feature existed.
add_executable(trainerControlStateTests trainer_control_state_test.cpp)
target_include_directories(trainerControlStateTests PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(trainerControlStateTests
    adai_core
    spdlog::spdlog
    GTest::gtest_main
    pthread
)
add_test(NAME TrainerControlStateTests COMMAND trainerControlStateTests)

# TrainerAdminConfig (TD-519) — the PUT /admin/config parser in adai_core.
add_executable(trainerAdminConfigTests trainer_admin_config_test.cpp)
target_include_directories(trainerAdminConfigTests PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(trainerAdminConfigTests adai_core spdlog::spdlog GTest::gtest_main pthread)
add_test(NAME TrainerAdminConfigTests COMMAND trainerAdminConfigTests)

# TrainerAdminAPI — real httplib::Server exercised with a real httplib::Client,
# same style as RegistryServer/ModelNameService's own routes tests. Gated on
# HTTPLIB_INCLUDE_DIR like the daemon itself (see src/CMakeLists.txt's
# BUILD_TRAINER_ADMIN block) — nothing to test when it isn't built.
if(HTTPLIB_INCLUDE_DIR)
    add_executable(trainerAdminApiTests
        trainer_admin_api_test.cpp
        ../src/TrainerAdminAPI.cpp
    )
    # nlohmann/json (vendored): /admin/status is parsed strictly (TD-520).
    target_include_directories(trainerAdminApiTests PRIVATE ${CMAKE_SOURCE_DIR}/src
        ${HTTPLIB_INCLUDE_DIR} ${CMAKE_SOURCE_DIR}/external)
    target_link_libraries(trainerAdminApiTests
        adai_core
        spdlog::spdlog
        pthread
        GTest::gtest_main
    )
    add_test(NAME TrainerAdminAPITests COMMAND trainerAdminApiTests)
else()
    message(STATUS "TrainerAdminAPITests not built (cpp-httplib not found)")
endif()

# TrainerServiceProxy (TD-172) — trainer_service's own admin HTTP listener. Same real-server,
# real-client style as TrainerAdminAPITests above; the "live child" side of its proxying tests
# uses a real TrainerAdminAPI instance too (see the test file's own header comment). Gated on
# HTTPLIB_INCLUDE_DIR like trainer_service itself (see src/CMakeLists.txt).
if(HTTPLIB_INCLUDE_DIR)
    add_executable(trainerServiceProxyTests
        trainer_service_proxy_test.cpp
        ../src/TrainerServiceProxy.cpp
        ../src/TrainerAdminAPI.cpp
    )
    # nlohmann/json (vendored): /admin/status is parsed strictly (TD-520).
    target_include_directories(trainerServiceProxyTests PRIVATE ${CMAKE_SOURCE_DIR}/src
        ${HTTPLIB_INCLUDE_DIR} ${CMAKE_SOURCE_DIR}/external)
    target_link_libraries(trainerServiceProxyTests
        adai_core
        spdlog::spdlog
        pthread
        GTest::gtest_main
    )
    add_test(NAME TrainerServiceProxyTests COMMAND trainerServiceProxyTests)
else()
    message(STATUS "TrainerServiceProxyTests not built (cpp-httplib not found)")
endif()

# ChildProcess (TD-172) — trainer_service's cross-platform launch/monitor helper. POSIX-only
# tests for now (see the test file's own header comment); the source itself still compiles its
# Windows branch under scripts/build_windows.sh, just not run-verified there either.
add_executable(childProcessTests
    child_process_test.cpp
    ../src/ChildProcess.cpp
)
target_include_directories(childProcessTests PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(childProcessTests
    adai_core
    spdlog::spdlog
    GTest::gtest_main
)
add_test(NAME ChildProcessTests COMMAND childProcessTests)

# TD-569: the training pass's progress heartbeat and trainer_service's stall-aware wait for a pass,
# against real child processes (POSIX; the heartbeat tests run everywhere).
add_executable(passHeartbeatTests
    pass_heartbeat_test.cpp
    ../src/ChildProcess.cpp
    ../src/PassSupervision.cpp
)
target_include_directories(passHeartbeatTests PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(passHeartbeatTests
    adai_core
    spdlog::spdlog
    GTest::gtest_main
)
add_test(NAME PassHeartbeatTests COMMAND passHeartbeatTests)

# IncrementalTrainer × TrainerControlState integration — proves
# should_auto_save()/cleanup_old_sessions() actually prefer an attached
# control state's live-tunable values over the config-file ones, via the
# same friend-class pattern ChatbotTrainerCacheTest uses.
add_executable(incrementalTrainerControlTests
    incremental_trainer_control_test.cpp
    ../src/IncrementalTrainer.cpp
    ../src/ChatbotTrainer.cpp
    ../src/Logger.cpp
    ../src/Config.cpp
    ../src/GenerationSettings.cpp  # TD-254: Config.cpp uses the shared generation limits
)
target_link_libraries(incrementalTrainerControlTests
    adai_models
    adai_nlp
    adai_transformer
    adai_attention
    adai_feedforward
    adai_layers
    adai_core
    spdlog::spdlog
    GTest::gtest_main
)
if(HTTPLIB_INCLUDE_DIR)
    target_link_libraries(incrementalTrainerControlTests adai_metrics_api)
    target_include_directories(incrementalTrainerControlTests PRIVATE ${HTTPLIB_INCLUDE_DIR})
endif()
add_test(NAME IncrementalTrainerControlTests COMMAND incrementalTrainerControlTests)

# Note: ChatbotTrainer's cooperative-abort-flag tests (was_aborted(), early
# epoch-loop exit on /admin/pause) live in chatbottrainer_test.cpp
# (ChatbotTrainerAbortTest fixture) — no separate target needed, it's part
# of the existing chatbottrainerTests binary above.
#
# There is deliberately no separate trainer_serve_loop_test.cpp: `serve`'s
# supervisory loop lives inline in IncrementalTrainingTool.cpp's main() with
# no extracted seam to call into directly, so its two real testable pieces —
# the idle-poll wake()/interruptible_sleep() primitive, and the
# IncrementalTrainer×TrainerControlState wiring it drives each iteration —
# are covered above (TrainerControlStateTests, IncrementalTrainerControlTests)
# instead of duplicating the loop's control flow against fabricated state.

# ============================================================================
# TD-043: scripts/ test suite
#
# A lightweight, dependency-free bash assertion harness (tests/scripts/
# harness.sh) plus one *_test.sh file per deployment-critical shell script,
# and two Python unittest suites for the two Python tools (check_file_status.py,
# gen_status_report.py) — neither bats-core nor pytest is installed or
# otherwise part of this project's toolchain, so this avoids introducing
# either as a new CI/dependency-file change for no benefit over plain bash/
# unittest here. Each test file is self-contained (locates its own target
# script via $CMAKE_SOURCE_DIR-relative path, never assumes a particular
# CWD) and safe to run as a normal, non-root ctest invocation: every
# install_*.sh/package_*.sh test either exercises argument-parsing/error
# paths that run before anything privileged or destructive, or — where a
# script supports it (install_oneapi_libs.sh's --dry-run, package_server_
# bundle.sh needing no root at all) — exercises its real happy path inside
# an isolated scratch directory.
set(ADAI_SCRIPTS_TEST_DIR "${CMAKE_SOURCE_DIR}/tests/scripts")
foreach(_script_test IN ITEMS
    build_windows_test.sh
    chatbot_gui_fixed_test.sh
    check_ports_test.sh
    check_tech_debt_test.sh
    docker_build_test.sh
    install_chatbot_api_test.sh
    install_cloudflared_test.sh
    install_incremental_trainer_test.sh
    install_metrics_service_test.sh
    install_mns_server_test.sh
    install_oneapi_libs_test.sh
    install_server_bundle_test.sh
    manual_test_reload_test.sh
    model_service_test.sh
    package_server_bundle_test.sh
    redeploy_server_bundle_test.sh
    package_sycl_test.sh
    ai_machine_deploy_test.sh
    package_sycl_gpu_tests_test.sh
    rekey_live_keystores_test.sh
    get_tv_duid_test.sh
    roku_deploy_test.sh
    roku_test_server_test.sh
    package_windows_test.sh
    run_chatbot_gui_test.sh
    run_chatbot_test.sh
    run_tests_test.sh
    test_chatbot_gui_comprehensive_test.sh
    test_chatbot_gui_test.sh
    test_config_reload_test.sh
    test_log_rotation_test.sh
    test_signal_handling_test.sh
    verify_cli_parallel_test.sh
    verify_gui_parallel_test.sh
)
    string(REPLACE ".sh" "" _test_name "${_script_test}")
    add_test(NAME ScriptsTests_${_test_name}
             COMMAND bash "${ADAI_SCRIPTS_TEST_DIR}/${_script_test}")
endforeach()
# TD-615: roku_test_server_test.sh runs a real metrics_api_server and exits 77 when none is built.
set_tests_properties(ScriptsTests_roku_test_server_test PROPERTIES SKIP_RETURN_CODE 77)

find_package(Python3 COMPONENTS Interpreter QUIET)
if(Python3_Interpreter_FOUND)
    # TD-045: same rationale as the TD-043 Python suites above — standard
    # library unittest only, run each test file directly rather than via
    # `-m unittest discover` so a single file's own name identifies it in
    # `ctest -R`.
    foreach(_py_test IN ITEMS
        test_check_file_status.py
        test_gen_status_report.py
        test_batch_api_client.py
        test_check_intel_driver_updates.py
        test_fix_markdown_lint.py
        test_monitor_training.py
        test_serve_dashboard.py
        test_get_samsung_dist_cert.py
        test_tizen_app_folder.py
        test_roku_app_folder.py
        test_roku_walk.py
    )
        string(REPLACE "test_" "" _py_test_name "${_py_test}")
        string(REPLACE ".py" "" _py_test_name "${_py_test_name}")
        add_test(NAME ScriptsTests_${_py_test_name}
                 COMMAND ${Python3_EXECUTABLE} "${ADAI_SCRIPTS_TEST_DIR}/${_py_test}")
    endforeach()
endif()

# ============================================================================
# TD-036: thin main() wrapper smoke tests
#
# ChatbotCLI_main.cpp, ChatbotGUI_main.cpp, ChatbotGUI_wrapper.cpp, and
# MnsManagerGUI_main.cpp are argv-parsing shims around already-tested library
# classes — a GTest unit test isn't a good fit for a main(), so each gets a
# scripted smoke test (same harness.sh as the TD-043 scripts/ suite above)
# invoking the real built binary with --help/-h and checking exit code +
# output, the same category as the manual QA scripts in scripts/, just
# automated. The two Qt-GUI ones are gated on the binary's own CMake target
# existing rather than re-deriving BUILD_GUI/Qt5_FOUND/Qt6_FOUND here, so
# they automatically no-op (rather than fail) on a non-GUI configure.
set(ADAI_SMOKE_TEST_DIR "${CMAKE_SOURCE_DIR}/tests/smoke")
add_test(NAME SmokeTests_chatbot_main
         COMMAND bash "${ADAI_SMOKE_TEST_DIR}/chatbot_main_test.sh")
if(TARGET chatbot_gui_binary)
    add_test(NAME SmokeTests_chatbot_gui_binary_main
             COMMAND bash "${ADAI_SMOKE_TEST_DIR}/chatbot_gui_binary_main_test.sh")
endif()
if(TARGET chatbot_gui)
    add_test(NAME SmokeTests_chatbot_gui_wrapper
             COMMAND bash "${ADAI_SMOKE_TEST_DIR}/chatbot_gui_wrapper_test.sh")
endif()
if(TARGET mns_manager_gui)
    add_test(NAME SmokeTests_mns_manager_gui_main
             COMMAND bash "${ADAI_SMOKE_TEST_DIR}/mns_manager_gui_main_test.sh")
endif()
# trainer_service's supervisory loop (TrainerServiceMain.cpp) against a stub pass: outcomes,
# pause/resume, the TD-569 stall stop and SIGTERM. About 90 s, most of it the 1-minute stall limit.
if(TARGET trainer_service)
    add_test(NAME SmokeTests_trainer_service_main
             COMMAND bash "${ADAI_SMOKE_TEST_DIR}/trainer_service_main_test.sh" "$<TARGET_FILE:trainer_service>")
    set_tests_properties(SmokeTests_trainer_service_main PROPERTIES TIMEOUT 300)
endif()

# ============================================================================
# TD-037: Qt Test widget suites for the two GUIs
#
# Each builds the real window class against an in-process stand-in for its server
# (tests/qt_widget_test_support.hpp), drives its widgets with QTest and checks what was sent and
# shown. Built with the GUI binaries they cover, when Qt Test (part of qtbase) is found; run on the
# offscreen platform so they need no display.
# ============================================================================
if(ADAI_QT_TEST_FOUND)
    if(Qt6_FOUND)
        set(_adai_qt_widget_libs Qt6::Widgets Qt6::Test)
    else()
        set(_adai_qt_widget_libs Qt5::Widgets Qt5::Test)
    endif()
    find_package(Threads)

    if(TARGET chatbot_gui_binary)
        add_executable(chatbotGuiWidgetTests
            chatbot_gui_widget_test.cpp
            ${CMAKE_SOURCE_DIR}/src/ChatbotGUI.cpp
            ${CMAKE_SOURCE_DIR}/src/ChatbotClient.cpp
            ${CMAKE_SOURCE_DIR}/src/ConversationFormat.cpp
            ${CMAKE_SOURCE_DIR}/src/GenerationSettings.cpp
        )
        set_target_properties(chatbotGuiWidgetTests PROPERTIES AUTOMOC ON)
        target_include_directories(chatbotGuiWidgetTests PRIVATE
            ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/external ${HTTPLIB_INCLUDE_DIR})
        target_link_libraries(chatbotGuiWidgetTests ${_adai_qt_widget_libs} Threads::Threads)
        add_test(NAME ChatbotGuiWidgetTests COMMAND chatbotGuiWidgetTests)
        set_tests_properties(ChatbotGuiWidgetTests PROPERTIES ENVIRONMENT "QT_QPA_PLATFORM=offscreen")
    endif()

    if(TARGET mns_manager_gui)
        add_executable(mnsManagerGuiWidgetTests
            mns_manager_gui_widget_test.cpp
            ${CMAKE_SOURCE_DIR}/src/MnsManagerGUI.cpp
            ${CMAKE_SOURCE_DIR}/src/MnsCliCommands.cpp
            ${CMAKE_SOURCE_DIR}/src/Config.cpp
        )
        set_target_properties(mnsManagerGuiWidgetTests PROPERTIES AUTOMOC ON)
        target_include_directories(mnsManagerGuiWidgetTests PRIVATE
            ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/external ${HTTPLIB_INCLUDE_DIR})
        target_link_libraries(mnsManagerGuiWidgetTests ${_adai_qt_widget_libs} adai_core spdlog::spdlog
            Threads::Threads)
        add_test(NAME MnsManagerGuiWidgetTests COMMAND mnsManagerGuiWidgetTests)
        set_tests_properties(MnsManagerGuiWidgetTests PROPERTIES ENVIRONMENT "QT_QPA_PLATFORM=offscreen")
    endif()
endif()

# ============================================================================
# TD-049: tizen-metrics-app JS test suite
#
# tizen-metrics-app/js/{chart,navigation,app}.js had never had any automated test — this app
# lives outside the C++/CMake build entirely, so there's no existing test infrastructure to
# extend. Node's built-in `node:test`/`node:assert` (stable since Node 18, no npm install, no
# package.json) plays the same role here that plain bash/unittest does for the scripts/ suite
# above: no new dependency footprint for a project that has never had one for JS. Each file's
# own real, unmodified source is executed via Node's built-in `vm` module against a small
# hand-written DOM/canvas stub (tests/tizen/dom_stub.js) covering exactly what these three files
# call — not jsdom or any other npm package. Wired as one ctest entry per file (matching the
# scripts/ convention) rather than pointing at the whole tests/tizen directory, since Node's
# directory-based test auto-discovery doesn't recognize this project's `*_test.js` naming
# (confirmed directly: `node --test tests/tizen` fails outright rather than silently finding zero
# tests, because nothing matches its default file-discovery glob).
find_program(NODE_EXECUTABLE node)
if(NODE_EXECUTABLE)
    foreach(_js_test IN ITEMS
        chart_test.js
        navigation_test.js
        app_test.js
        app_dashboard_test.js
        shared_fixtures_test.js
    )
        string(REPLACE "_test.js" "" _js_test_name "${_js_test}")
        add_test(NAME TizenJsTests_${_js_test_name}
                 COMMAND ${NODE_EXECUTABLE} --test "${CMAKE_SOURCE_DIR}/tests/tizen/${_js_test}")
    endforeach()

    # TD-609: roku-metrics-app's off-device tests. They need two npm packages the owner allowed for these tests
    # only (brs-node's brs-cli and brighterscript's bsc, pinned in tests/roku/package.json; `npm ci` there). Each
    # entry exits 77 without them, which ctest reports as skipped. The runner self-test and the bsc check are run
    # directly, not through `node --test`, so that exit code reaches ctest.
    add_test(NAME RokuTests_runner COMMAND ${NODE_EXECUTABLE} "${CMAKE_SOURCE_DIR}/tests/roku/runner_test.js")
    add_test(NAME RokuTests_bsc COMMAND ${NODE_EXECUTABLE} "${CMAKE_SOURCE_DIR}/tests/roku/run_bsc.js")
    set_tests_properties(RokuTests_runner RokuTests_bsc PROPERTIES SKIP_RETURN_CODE 77)
    foreach(_brs_test IN ITEMS
        shared_fixtures_test.brs
        settings_test.brs
        display_test.brs
        polling_test.brs
        poll_run_test.brs
        dashboard_test.brs
        picker_test.brs
        settings_form_test.brs
        chart_math_test.brs
        gauge_test.brs
        sample_quality_test.brs
        awake_test.brs
    )
        string(REPLACE "_test.brs" "" _brs_test_name "${_brs_test}")
        add_test(NAME RokuBrsTests_${_brs_test_name}
                 COMMAND ${NODE_EXECUTABLE} "${CMAKE_SOURCE_DIR}/tests/roku/run_brs_tests.js"
                         "${CMAKE_SOURCE_DIR}/tests/roku/${_brs_test}")
        set_tests_properties(RokuBrsTests_${_brs_test_name} PROPERTIES SKIP_RETURN_CODE 77)
        # TD-619: the same suite as on a Roku, where brs-cli differs (Int() takes a Float; a JSON fraction is a
        # Double), found on the owner's TV.
        add_test(NAME RokuBrsTests_${_brs_test_name}_tv
                 COMMAND ${NODE_EXECUTABLE} "${CMAKE_SOURCE_DIR}/tests/roku/run_brs_tests.js"
                         "${CMAKE_SOURCE_DIR}/tests/roku/${_brs_test}" --tv)
        set_tests_properties(RokuBrsTests_${_brs_test_name}_tv PROPERTIES SKIP_RETURN_CODE 77)
    endforeach()
endif()

# TD-064: no test in this file had a TIMEOUT property, so ctest had no way to
# bound a hung test — confirmed the hard way when paralleldataloaderTests hung
# for ~9 hours under a full `ctest -j8` run (both its threads genuinely
# blocked in futex_wait_queue per /proc, 0% CPU — a real, if not yet
# root-caused, intermittent hang, not a busy-spin). 1200s (20 min) is chosen
# with headroom above the slowest legitimately-long suites observed in this
# same run (EncoderDecoderTests ~623s, IncrementalTrainerTests ~531s,
# RAGBERTComparisonTests ~508s), so a genuine hang now fails loudly within a
# bounded time instead of blocking a CI run indefinitely. Set last so it
# applies to every test already registered above.
get_property(_adai_all_tests DIRECTORY PROPERTY TESTS)
if(_adai_all_tests)
    set_tests_properties(${_adai_all_tests} PROPERTIES TIMEOUT 1200)
endif()

message(STATUS "Configured 57+ test suites using library targets (including Config, Logger, IncrementalTrainer, LLMEncoder, DocumentStore, RAGInference, BatchProcessor, BatchedInferenceEngine, SpeculativeDecoding, VocabBuilder, ChatbotAPI, ChatbotTrainer, GenerationQuality, GenerationQualityAsync, PaddingEfficiency, AdaptiveClipping, ModelSerializer, StaleDetection, BackgroundLaunch, integration, RAG/BERT comparison, Phase 5, DatasetRegistry, DatasetRegistryLive, DataFetcher, FtpDataServer, DataTransport, DataTransportFtp, StartupSweep, TrainingSampleMeta, and TrainerAdminAPI tests)")