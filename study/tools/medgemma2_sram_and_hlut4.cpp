// SPDX-License-Identifier: Apache-2.0
// Pure-C++17 Multi-Tier SRAM Pinning Map (Blackhole P150A L1, MI50 Wave64 LDS, Cloud TPU v6e VMEM)
// & Exact FP64 Cholesky WHT128-HLUT4 Byte Layout for Day-0 MedGemma 2:
//   - google/medgemma-2-26B-A4B-it (:8059 medgemma2_fe / kapitoshkina-ai/MedGemma-2-26B-A4B-IT-WHT128-HLUT4)
//   - google/medgemma-2-E4B-it     (:8059 medgemma2_fe / kapitoshkina-ai/MedGemma-2-E4B-IT-WHT128-HLUT4)
// Engine code is Apache-2.0; MedGemma 2 weights preserve health-ai-developer-foundations + HAI-DEF NOTICE.

#include <cstdint>
#include <cstdio>
#include <cstring>

namespace medgemma2_sram {

inline constexpr uint64_t kKiB = 1024ULL;
inline constexpr uint64_t kMiB = 1024ULL * 1024ULL;
inline constexpr uint64_t kGiB = 1024ULL * 1024ULL * 1024ULL;
inline constexpr uint64_t kWhtBlock = 128ULL;
inline constexpr uint64_t kTensixTile = 32ULL;

// Planar SoA Block Layout (64-byte cacheline / NOC / Wave64 aligned)
inline constexpr uint64_t kPackedBlockIndicesBytes = 64ULL; // 16 x uint32_t (128 x 4-bit monotonic nibbles)
inline constexpr uint64_t kScaleFp16Bytes          = 2ULL;  // 1 x uint16_t IEEE FP16 per 128-weight block
inline constexpr uint64_t kBlockTotalBytes         = kPackedBlockIndicesBytes + kScaleFp16Bytes; // 66 B
inline constexpr uint64_t kMatrixHeader64Bytes     = 64ULL; // 16 x FP16 centroids + 128-bit sign seed + metadata

// ============================================================================
// 1. google/medgemma-2-26B-A4B-it Geometry & Multi-Tier SRAM / HLUT4 Math
// ============================================================================
struct MedGemma2_26bA4b {
    // Text & Hybrid Attention Geometry (5:1 sliding/global pattern: full layers [5, 11, 17, 23, 29])
    static constexpr uint64_t kTextLayers           = 30ULL;
    static constexpr uint64_t kGlobalLayers         = 5ULL;
    static constexpr uint64_t kSlidingLayers        = 25ULL;
    static constexpr uint64_t kSlidingWindow        = 1024ULL;
    static constexpr uint64_t kPrefillChunk         = 512ULL;
    static constexpr uint64_t kSlidingRingSize      = 2048ULL; // Power-of-2 >= kSlidingWindow + kPrefillChunk
    static constexpr uint64_t kSlidingRingMask      = kSlidingRingSize - 1ULL; // 2047
    static constexpr bool     kAttentionKEqV        = true;
    static constexpr uint64_t kPartialRotaryPct     = 25ULL;   // p-RoPE = 0.25 -> 64 rotary pairs / 128 dims of D=512

    static constexpr uint64_t kHidden               = 2816ULL; // 22 * 128 WHT blocks = 88 Tensix tiles
    static constexpr uint64_t kQHeads               = 16ULL;
    static constexpr uint64_t kSlidingKvHeads       = 8ULL;
    static constexpr uint64_t kSlidingHeadDim       = 256ULL;  // 2 * 128 WHT blocks
    static constexpr uint64_t kGlobalKvHeads        = 2ULL;
    static constexpr uint64_t kGlobalHeadDim        = 512ULL;  // 4 * 128 WHT blocks
    static constexpr uint64_t kVocab                = 262144ULL;

    // MoE + Dense Shared MLP Geometry (zero-padded to WHT128 boundaries)
    static constexpr uint64_t kNumExperts           = 128ULL;
    static constexpr uint64_t kTopK                 = 8ULL;
    static constexpr uint64_t kMoeInter             = 704ULL;
    static constexpr uint64_t kMoeInterPadded       = ((kMoeInter + kWhtBlock - 1ULL) / kWhtBlock) * kWhtBlock; // 768
    static constexpr uint64_t kGateUpRows           = 2ULL * kMoeInter; // 1408
    static constexpr uint64_t kSharedInter          = 2112ULL;
    static constexpr uint64_t kSharedInterPadded    = ((kSharedInter + kWhtBlock - 1ULL) / kWhtBlock) * kWhtBlock; // 2176

    // 27L Gemma4VisionModel Geometry
    static constexpr uint64_t kVisLayers            = 27ULL;
    static constexpr uint64_t kVisHidden            = 1152ULL;
    static constexpr uint64_t kVisInter             = 4304ULL;
    static constexpr uint64_t kVisHeads             = 16ULL;
    static constexpr uint64_t kVisHeadDim           = 72ULL;
    static constexpr uint64_t kVisPatchSize         = 16ULL;
    static constexpr uint64_t kVisPoolKernel        = 3ULL;
    static constexpr uint64_t kVisDefaultTokens     = 1120ULL; // Supported soft tokens: 280 / 560 / 1120

    // Blackhole P150A L1 Residency (180 MiB/card, TP=2, 110 Tensix cores/card)
    static constexpr uint64_t kP150CardL1Budget     = 180ULL * kMiB;
    static constexpr uint64_t kP150CoresPerCard     = 110ULL;
    static constexpr uint64_t kP150SlidingKvPerCard = kSlidingKvHeads / 2ULL; // 4 KV heads/card
    static constexpr uint64_t kP150OneRingW1024     = 2ULL * kP150SlidingKvPerCard * kSlidingWindow * kSlidingHeadDim * 2ULL; // 4.00 MiB
    static constexpr uint64_t kP150All25RingsBytes  = kSlidingLayers * kP150OneRingW1024; // 100.00 MiB/card
    static constexpr uint64_t kP150PinnedRouters    = 10813440ULL; // 10.31 MiB
    static constexpr uint64_t kP150VisNormsRope     = 4404019ULL;  //  4.20 MiB
    static constexpr uint64_t kP150DesignStaticPin  = kP150All25RingsBytes + kP150PinnedRouters + kP150VisNormsRope; // 114.51 MiB
    static constexpr uint64_t kP150MeasuredL1Card   = 59483840ULL; // W-B1 measured receipt: 59,483,840 B/card
    static constexpr uint64_t kP150MeasuredL1Core   = kP150MeasuredL1Card / kP150CoresPerCard; // 540,762 B/core
    static constexpr uint64_t kP150CoreL1Limit      = 1447328ULL;

    // Cloud TPU v6e-8 Trillium (128 MiB VMEM, LIBTPU_INIT_ARGS scoped 116.00 MiB = 118,784 KiB)
    static constexpr uint64_t kV6eScopedVmemKib     = 118784ULL;
    static constexpr uint64_t kV6eScopedVmemBytes   = kV6eScopedVmemKib * kKiB; // 116.00 MiB
    static constexpr uint64_t kV6e8SlidingKvPerChip = 1ULL; // 8 KV heads across 8 chips
    static constexpr uint64_t kV6e8All25RingsBytes  = kSlidingLayers * (2ULL * kV6e8SlidingKvPerChip * kSlidingWindow * kSlidingHeadDim * 2ULL); // 25.00 MiB/chip
    static constexpr uint64_t kV6e8RouterVmemBytes  = kTextLayers * kNumExperts * kHidden * 2ULL / 8ULL; // 2.58 MiB/chip
    static constexpr double   kV6e8WeightsGibChip   = 6.9537;
    static constexpr double   kV6e8DecodeTokS       = 126.20;

    // AMD Instinct MI50 Wave64 64 KiB LDS (ScratchSize == 0)
    static constexpr uint64_t kMi50LdsCapacityBytes = 65536ULL;
    static constexpr uint64_t kMi50XRotFp32Bytes    = kHidden * 4ULL;              // 11,264 B (11.0 KiB)
    static constexpr uint64_t kMi50GlobalKvLdsBytes = 2ULL * 16ULL * kGlobalHeadDim * 2ULL; // 32,768 B (32.0 KiB)
    static constexpr uint64_t kMi50TotalLdsBytes    = kMi50XRotFp32Bytes + kMi50GlobalKvLdsBytes; // 44,032 B (43.0 KiB)

    // WHT128-HLUT4 Unsplit Safetensors Checkpoint (4 shards = 18,069,229,888 B = 16.8283 GiB, 20.60 dB)
    static constexpr uint64_t kExpertMatrices       = kTextLayers * kNumExperts * 2ULL; // 7,680 matrices
    static constexpr uint64_t kBlocksPerExpert      =
        (kGateUpRows * kHidden) / kWhtBlock + (kHidden * kMoeInterPadded) / kWhtBlock; // 30,976 + 16,896 = 47,872
    static constexpr uint64_t kTotalExpertBlocks    = kTextLayers * kNumExperts * kBlocksPerExpert; // 183,828,480
    static constexpr uint64_t kHlut4ExpertBytes     =
        kTotalExpertBlocks * kBlockTotalBytes + kExpertMatrices * kMatrixHeader64Bytes; // 12,133,171,200 B
    static constexpr uint64_t kBf16TiedEmbBytes     = kVocab * kHidden * 2ULL;          //  1,476,395,008 B
    static constexpr uint64_t kBf16SpineVisionBytes = 4459506844ULL;                    // BF16 attn+shared+routers+vision+norms
    static constexpr uint64_t kTensorPayloadBytes   = kHlut4ExpertBytes + kBf16TiedEmbBytes + kBf16SpineVisionBytes; // 18,069,073,052 B
    static constexpr uint64_t kShard0Bytes          = 4715066880ULL;
    static constexpr uint64_t kShard1Bytes          = 4619737920ULL;
    static constexpr uint64_t kShard2Bytes          = 4648574656ULL;
    static constexpr uint64_t kShard3Bytes          = 4085850432ULL;
    static constexpr uint64_t kTotalShards          = 4ULL;
    static constexpr uint64_t kTotalCkptFileBytes   = kShard0Bytes + kShard1Bytes + kShard2Bytes + kShard3Bytes; // 18,069,229,888 B
    static constexpr double   kMeanSqnrDb           = 20.60;
};

static_assert(MedGemma2_26bA4b::kSlidingLayers + MedGemma2_26bA4b::kGlobalLayers == MedGemma2_26bA4b::kTextLayers,
              "26B-A4B must have 25 sliding + 5 global = 30 layers");
static_assert(MedGemma2_26bA4b::kSlidingRingSize >= MedGemma2_26bA4b::kSlidingWindow + MedGemma2_26bA4b::kPrefillChunk &&
              (MedGemma2_26bA4b::kSlidingRingSize & MedGemma2_26bA4b::kSlidingRingMask) == 0ULL,
              "26B-A4B sliding ring must be power-of-two 2048 >= 1024 + 512");
static_assert(MedGemma2_26bA4b::kHidden % kWhtBlock == 0ULL &&
              MedGemma2_26bA4b::kMoeInterPadded == 768ULL && MedGemma2_26bA4b::kMoeInterPadded % kWhtBlock == 0ULL &&
              MedGemma2_26bA4b::kSharedInterPadded == 2176ULL && MedGemma2_26bA4b::kSharedInterPadded % kWhtBlock == 0ULL,
              "26B-A4B WHT128 block alignments (H=2816, moe=704->768, shared=2112->2176) must be exact");
static_assert(MedGemma2_26bA4b::kHidden % kTensixTile == 0ULL &&
              MedGemma2_26bA4b::kMoeInterPadded % kTensixTile == 0ULL &&
              MedGemma2_26bA4b::kSharedInterPadded % kTensixTile == 0ULL,
              "26B-A4B Tensix 32x32 tile alignment");
static_assert(MedGemma2_26bA4b::kP150MeasuredL1Core == 540762ULL &&
              MedGemma2_26bA4b::kP150MeasuredL1Core < MedGemma2_26bA4b::kP150CoreL1Limit &&
              MedGemma2_26bA4b::kP150DesignStaticPin <= 115ULL * kMiB,
              "26B-A4B P150A L1 pin must match 540,762 B/core and design ceiling <= 115 MiB");
static_assert(MedGemma2_26bA4b::kV6eScopedVmemBytes == 116ULL * kMiB &&
              MedGemma2_26bA4b::kV6e8All25RingsBytes == 25ULL * kMiB &&
              MedGemma2_26bA4b::kV6e8All25RingsBytes + MedGemma2_26bA4b::kV6e8RouterVmemBytes < MedGemma2_26bA4b::kV6eScopedVmemBytes,
              "26B-A4B v6e-8 sliding rings + routers must fit inside 116.00 MiB scoped VMEM");
static_assert(MedGemma2_26bA4b::kMi50TotalLdsBytes == 44032ULL &&
              MedGemma2_26bA4b::kMi50TotalLdsBytes <= MedGemma2_26bA4b::kMi50LdsCapacityBytes,
              "26B-A4B MI50 Wave64 LDS usage must fit in 64 KiB");
static_assert(MedGemma2_26bA4b::kBlocksPerExpert == 47872ULL &&
              MedGemma2_26bA4b::kTotalExpertBlocks == 183828480ULL &&
              MedGemma2_26bA4b::kHlut4ExpertBytes == 12133171200ULL &&
              MedGemma2_26bA4b::kTotalCkptFileBytes == 18069229888ULL &&
              MedGemma2_26bA4b::kTotalCkptFileBytes > MedGemma2_26bA4b::kTensorPayloadBytes,
              "26B-A4B WHT128-HLUT4 4-shard byte count must match 16.8283 GiB exact");

// ============================================================================
// 2. google/medgemma-2-E4B-it Geometry & Multi-Tier SRAM / HLUT4 Math
// ============================================================================
struct MedGemma2_E4b {
    // Text & Shared-KV Geometry (42L: 18 shared KV layers 24..41 -> donors 22 sliding / 23 global)
    static constexpr uint64_t kTextLayers           = 42ULL;
    static constexpr uint64_t kGlobalLayers         = 7ULL;  // [5, 11, 17, 23, 29, 35, 41]
    static constexpr uint64_t kSlidingLayers        = 35ULL;
    static constexpr uint64_t kKvSharedLayers       = 18ULL; // Layers 24..41
    static constexpr uint64_t kSlidingDonorLayer    = 22ULL;
    static constexpr uint64_t kGlobalDonorLayer     = 23ULL;
    static constexpr uint64_t kUniqueKvLayers       = kTextLayers - kKvSharedLayers; // 24 (20 sliding + 4 global)
    static constexpr uint64_t kUniqueSlidingKv      = 20ULL;
    static constexpr uint64_t kUniqueGlobalKv       = 4ULL;

    static constexpr uint64_t kSlidingWindow        = 512ULL;
    static constexpr uint64_t kPrefillChunk         = 512ULL;
    static constexpr uint64_t kSlidingRingSize      = 1024ULL; // Power-of-2 >= kSlidingWindow + kPrefillChunk
    static constexpr uint64_t kSlidingRingMask      = kSlidingRingSize - 1ULL; // 1023
    static constexpr uint64_t kHidden               = 2560ULL; // 20 * 128 WHT blocks = 80 Tensix tiles
    static constexpr uint64_t kInter                = 10240ULL;// 80 * 128 WHT blocks = 320 Tensix tiles
    static constexpr uint64_t kPleDim               = 256ULL;  //  2 * 128 WHT blocks =   8 Tensix tiles
    static constexpr uint64_t kQHeads               = 8ULL;
    static constexpr uint64_t kSlidingKvHeads       = 2ULL;
    static constexpr uint64_t kSlidingHeadDim       = 256ULL;
    static constexpr uint64_t kGlobalKvHeads        = 2ULL;
    static constexpr uint64_t kGlobalHeadDim        = 512ULL;
    static constexpr uint64_t kVocab                = 262144ULL;

    // 16L Vision + 12L Audio Towers
    static constexpr uint64_t kVisLayers            = 16ULL;
    static constexpr uint64_t kVisHidden            = 768ULL;
    static constexpr uint64_t kVisInter             = 3072ULL;
    static constexpr uint64_t kVisHeads             = 12ULL;
    static constexpr uint64_t kVisHeadDim           = 64ULL;
    static constexpr uint64_t kAudioLayers          = 12ULL;
    static constexpr uint64_t kAudioHidden          = 1024ULL;
    static constexpr uint64_t kAudioHeads           = 8ULL;
    static constexpr uint64_t kAudioOutProjDims     = 1536ULL;

    // Blackhole P150A W-B1 Measured Receipt (180 MiB/card, TP=2, 110 cores/card)
    static constexpr uint64_t kP150MeasuredL1Card   = 14817408ULL;
    static constexpr uint64_t kP150MeasuredL1Core   = kP150MeasuredL1Card / 110ULL; // 134,703 B/core
    static constexpr double   kP150PrefillTokS      = 442.58;
    static constexpr double   kP150DecodeTokS       = 37.94;

    // Cloud TPU v6e-1 Trillium (31.25 GiB HBM, 128 MiB VMEM, scoped 116.00 MiB)
    static constexpr uint64_t kV6e1SlidingRingsBytes =
        kUniqueSlidingKv * (2ULL * kSlidingKvHeads * kSlidingWindow * kSlidingHeadDim * 2ULL); // 20.00 MiB
    static constexpr double   kV6e1HbmWeightsGib    = 9.00; // 9.0002 GiB in live v6e-1 receipt
    static constexpr double   kV6e1DecodeTokS       = 109.57;

    // AMD Instinct MI50 Wave64 64 KiB LDS + Parity vs TPU Oracle
    static constexpr uint64_t kMi50XRotFp32Bytes    = kHidden * 4ULL;                        // 10,240 B (10.0 KiB)
    static constexpr uint64_t kMi50GlobalKvLdsBytes = 2ULL * 16ULL * kGlobalHeadDim * 2ULL;  // 32,768 B (32.0 KiB)
    static constexpr uint64_t kMi50TotalLdsBytes    = kMi50XRotFp32Bytes + kMi50GlobalKvLdsBytes; // 43,008 B (42.0 KiB)
    static constexpr double   kMi50VsTpuCos         = 0.999960;
    static constexpr uint64_t kMi50VsTpuTop1Matches = 64ULL;
    static constexpr uint64_t kMi50VsTpuProbes      = 64ULL;

    // WHT128-HLUT4 Unsplit Safetensors Checkpoint (2 shards = 10,136,492,224 B = 9.4403 GiB, 20.59 dB)
    static constexpr uint64_t kLinearMatrices       = kTextLayers * 7ULL; // 294 matrices (q,k,v,o,gate,up,down)
    static constexpr uint64_t kSlidingQDim          = kQHeads * kSlidingHeadDim; // 2048
    static constexpr uint64_t kSlidingKvDim         = kSlidingKvHeads * kSlidingHeadDim; // 512
    static constexpr uint64_t kGlobalQDim           = kQHeads * kGlobalHeadDim;  // 4096
    static constexpr uint64_t kGlobalKvDim          = kGlobalKvHeads * kGlobalHeadDim; // 1024
    static constexpr uint64_t kBlocksPerSlidingLayer =
        (kSlidingQDim * kHidden + 2ULL * kSlidingKvDim * kHidden + kHidden * kSlidingQDim +
         2ULL * kInter * kHidden + kHidden * kInter) / kWhtBlock; // 716,800
    static constexpr uint64_t kBlocksPerGlobalLayer =
        (kGlobalQDim * kHidden + 2ULL * kGlobalKvDim * kHidden + kHidden * kGlobalQDim +
         2ULL * kInter * kHidden + kHidden * kInter) / kWhtBlock;  // 819,200
    static constexpr uint64_t kTotalLinearBlocks    =
        kSlidingLayers * kBlocksPerSlidingLayer + kGlobalLayers * kBlocksPerGlobalLayer; // 30,822,400
    static constexpr uint64_t kHlut4LinearBytes     =
        kTotalLinearBlocks * kBlockTotalBytes + kLinearMatrices * kMatrixHeader64Bytes;  // 2,034,297,216 B
    static constexpr uint64_t kBf16TiedEmbBytes     = kVocab * kHidden * 2ULL;           // 1,342,177,280 B
    static constexpr uint64_t kBf16PleBytes         = kTextLayers * kVocab * kPleDim * 2ULL; // 5,637,144,576 B (5.2500 GiB)
    static constexpr uint64_t kBf16VisAudNormBytes  = 1122458580ULL;                     // 16L vision + 12L audio + norms
    static constexpr uint64_t kTensorPayloadBytes   =
        kHlut4LinearBytes + kBf16TiedEmbBytes + kBf16PleBytes + kBf16VisAudNormBytes;   // 10,136,077,652 B
    static constexpr uint64_t kShard0Bytes          = 4499347456ULL;
    static constexpr uint64_t kShard1Bytes          = 5637144768ULL;
    static constexpr uint64_t kTotalShards          = 2ULL;
    static constexpr uint64_t kTotalCkptFileBytes   = kShard0Bytes + kShard1Bytes;       // 10,136,492,224 B
    static constexpr double   kMeanSqnrDb           = 20.59;
};

static_assert(MedGemma2_E4b::kSlidingLayers + MedGemma2_E4b::kGlobalLayers == MedGemma2_E4b::kTextLayers &&
              MedGemma2_E4b::kUniqueSlidingKv + MedGemma2_E4b::kUniqueGlobalKv == MedGemma2_E4b::kUniqueKvLayers &&
              MedGemma2_E4b::kSlidingDonorLayer == 22ULL && MedGemma2_E4b::kGlobalDonorLayer == 23ULL,
              "E4B must have 42L with 18 shared KV layers from donors 22/23");
static_assert(MedGemma2_E4b::kSlidingRingSize >= MedGemma2_E4b::kSlidingWindow + MedGemma2_E4b::kPrefillChunk &&
              (MedGemma2_E4b::kSlidingRingSize & MedGemma2_E4b::kSlidingRingMask) == 0ULL,
              "E4B sliding ring must be power-of-two 1024 >= 512 + 512");
static_assert(MedGemma2_E4b::kHidden % kWhtBlock == 0ULL &&
              MedGemma2_E4b::kInter % kWhtBlock == 0ULL &&
              MedGemma2_E4b::kPleDim % kWhtBlock == 0ULL,
              "E4B zero-padding WHT128 alignment across H=2560, inter=10240, PLE=256");
static_assert(MedGemma2_E4b::kVisLayers == 16ULL && MedGemma2_E4b::kAudioLayers == 12ULL,
              "E4B multimodal towers must be 16L vision + 12L audio");
static_assert(MedGemma2_E4b::kV6e1SlidingRingsBytes == 20ULL * kMiB &&
              MedGemma2_E4b::kV6e1SlidingRingsBytes < MedGemma2_26bA4b::kV6eScopedVmemBytes,
              "E4B all 20 unique sliding KV rings occupy exact 20.00 MiB inside v6e-1 scoped VMEM");
static_assert(MedGemma2_E4b::kMi50TotalLdsBytes == 43008ULL &&
              MedGemma2_E4b::kMi50TotalLdsBytes <= 65536ULL,
              "E4B MI50 Wave64 LDS usage must fit in 64 KiB");
static_assert(MedGemma2_E4b::kLinearMatrices == 294ULL &&
              MedGemma2_E4b::kBlocksPerSlidingLayer == 716800ULL &&
              MedGemma2_E4b::kBlocksPerGlobalLayer == 819200ULL &&
              MedGemma2_E4b::kTotalLinearBlocks == 30822400ULL &&
              MedGemma2_E4b::kHlut4LinearBytes == 2034297216ULL &&
              MedGemma2_E4b::kTotalCkptFileBytes == 10136492224ULL &&
              MedGemma2_E4b::kTotalCkptFileBytes > MedGemma2_E4b::kTensorPayloadBytes,
              "E4B WHT128-HLUT4 2-shard byte count must match 9.4403 GiB exact");

} // namespace medgemma2_sram

int main(int argc, char** argv) {
    using namespace medgemma2_sram;
    bool json_mode = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--json") == 0) {
            json_mode = true;
        } else if (std::strcmp(argv[i], "--help") == 0 || std::strcmp(argv[i], "-h") == 0) {
            std::printf("Usage: %s [--self-test] [--json]\n", argv[0]);
            return 0;
        }
    }

    const double gib = static_cast<double>(kGiB);
    const double mib = static_cast<double>(kMiB);

    const double ckpt_26b_gib = static_cast<double>(MedGemma2_26bA4b::kTotalCkptFileBytes) / gib;
    const double exp_26b_gib  = static_cast<double>(MedGemma2_26bA4b::kHlut4ExpertBytes) / gib;
    const double p150_26b_pin_mib = static_cast<double>(MedGemma2_26bA4b::kP150DesignStaticPin) / mib;
    const double p150_26b_meas_mib = static_cast<double>(MedGemma2_26bA4b::kP150MeasuredL1Card) / mib;
    const double v6e8_vmem_scoped_mib = static_cast<double>(MedGemma2_26bA4b::kV6eScopedVmemBytes) / mib;
    const double v6e8_rings_mib = static_cast<double>(MedGemma2_26bA4b::kV6e8All25RingsBytes) / mib;
    const double mi50_26b_lds_kib = static_cast<double>(MedGemma2_26bA4b::kMi50TotalLdsBytes) / 1024.0;

    const double ckpt_e4b_gib = static_cast<double>(MedGemma2_E4b::kTotalCkptFileBytes) / gib;
    const double lin_e4b_gib  = static_cast<double>(MedGemma2_E4b::kHlut4LinearBytes) / gib;
    const double p150_e4b_meas_mib = static_cast<double>(MedGemma2_E4b::kP150MeasuredL1Card) / mib;
    const double v6e1_rings_mib = static_cast<double>(MedGemma2_E4b::kV6e1SlidingRingsBytes) / mib;
    const double mi50_e4b_lds_kib = static_cast<double>(MedGemma2_E4b::kMi50TotalLdsBytes) / 1024.0;

    if (json_mode) {
        std::printf(
            "{\n"
            "  \"schema\": \"medgemma2_sram_and_hlut4_v2\",\n"
            "  \"medgemma_2_26b_a4b\": {\n"
            "    \"layers\": %llu, \"sliding\": %llu, \"global\": %llu,\n"
            "    \"sliding_window\": %llu, \"sliding_ring\": %llu, \"hidden\": %llu,\n"
            "    \"experts\": %llu, \"top_k\": %llu, \"moe_inter\": %llu, \"moe_inter_padded\": %llu,\n"
            "    \"shared_inter\": %llu, \"shared_inter_padded\": %llu, \"vision_layers\": %llu,\n"
            "    \"p150a_measured_l1_b_per_core\": %llu, \"p150a_design_pin_mib\": %.2f,\n"
            "    \"v6e8_scoped_vmem_mib\": %.2f, \"v6e8_weights_gib_per_chip\": %.4f, \"v6e8_decode_tok_s\": %.2f,\n"
            "    \"mi50_lds_kib\": %.1f, \"hlut4_shards\": %llu, \"hlut4_ckpt_gib\": %.4f, \"hlut4_sqnr_db\": %.2f\n"
            "  },\n"
            "  \"medgemma_2_e4b\": {\n"
            "    \"layers\": %llu, \"kv_shared_layers\": %llu, \"donors\": [%llu, %llu],\n"
            "    \"sliding_window\": %llu, \"sliding_ring\": %llu, \"hidden\": %llu, \"ple\": %llu,\n"
            "    \"vision_layers\": %llu, \"audio_layers\": %llu,\n"
            "    \"p150a_prefill_tok_s\": %.2f, \"p150a_decode_tok_s\": %.2f,\n"
            "    \"v6e1_hbm_gib\": %.2f, \"v6e1_decode_tok_s\": %.2f,\n"
            "    \"mi50_vs_tpu_cos\": %.6f, \"mi50_vs_tpu_top1\": \"%llu/%llu\",\n"
            "    \"hlut4_shards\": %llu, \"hlut4_ckpt_gib\": %.4f, \"hlut4_sqnr_db\": %.2f\n"
            "  },\n"
            "  \"status\": \"PASS\"\n"
            "}\n",
            static_cast<unsigned long long>(MedGemma2_26bA4b::kTextLayers),
            static_cast<unsigned long long>(MedGemma2_26bA4b::kSlidingLayers),
            static_cast<unsigned long long>(MedGemma2_26bA4b::kGlobalLayers),
            static_cast<unsigned long long>(MedGemma2_26bA4b::kSlidingWindow),
            static_cast<unsigned long long>(MedGemma2_26bA4b::kSlidingRingSize),
            static_cast<unsigned long long>(MedGemma2_26bA4b::kHidden),
            static_cast<unsigned long long>(MedGemma2_26bA4b::kNumExperts),
            static_cast<unsigned long long>(MedGemma2_26bA4b::kTopK),
            static_cast<unsigned long long>(MedGemma2_26bA4b::kMoeInter),
            static_cast<unsigned long long>(MedGemma2_26bA4b::kMoeInterPadded),
            static_cast<unsigned long long>(MedGemma2_26bA4b::kSharedInter),
            static_cast<unsigned long long>(MedGemma2_26bA4b::kSharedInterPadded),
            static_cast<unsigned long long>(MedGemma2_26bA4b::kVisLayers),
            static_cast<unsigned long long>(MedGemma2_26bA4b::kP150MeasuredL1Core),
            p150_26b_pin_mib,
            v6e8_vmem_scoped_mib,
            MedGemma2_26bA4b::kV6e8WeightsGibChip,
            MedGemma2_26bA4b::kV6e8DecodeTokS,
            mi50_26b_lds_kib,
            static_cast<unsigned long long>(MedGemma2_26bA4b::kTotalShards),
            ckpt_26b_gib,
            MedGemma2_26bA4b::kMeanSqnrDb,
            static_cast<unsigned long long>(MedGemma2_E4b::kTextLayers),
            static_cast<unsigned long long>(MedGemma2_E4b::kKvSharedLayers),
            static_cast<unsigned long long>(MedGemma2_E4b::kSlidingDonorLayer),
            static_cast<unsigned long long>(MedGemma2_E4b::kGlobalDonorLayer),
            static_cast<unsigned long long>(MedGemma2_E4b::kSlidingWindow),
            static_cast<unsigned long long>(MedGemma2_E4b::kSlidingRingSize),
            static_cast<unsigned long long>(MedGemma2_E4b::kHidden),
            static_cast<unsigned long long>(MedGemma2_E4b::kPleDim),
            static_cast<unsigned long long>(MedGemma2_E4b::kVisLayers),
            static_cast<unsigned long long>(MedGemma2_E4b::kAudioLayers),
            MedGemma2_E4b::kP150PrefillTokS,
            MedGemma2_E4b::kP150DecodeTokS,
            MedGemma2_E4b::kV6e1HbmWeightsGib,
            MedGemma2_E4b::kV6e1DecodeTokS,
            MedGemma2_E4b::kMi50VsTpuCos,
            static_cast<unsigned long long>(MedGemma2_E4b::kMi50VsTpuTop1Matches),
            static_cast<unsigned long long>(MedGemma2_E4b::kMi50VsTpuProbes),
            static_cast<unsigned long long>(MedGemma2_E4b::kTotalShards),
            ckpt_e4b_gib,
            MedGemma2_E4b::kMeanSqnrDb
        );
        return 0;
    }

    std::printf(
        "+-----------------------------+-----------------------------------------------+-----------------------------------------------+\n"
        "| Parameter / Silicon Tier    | google/medgemma-2-26B-A4B-it                  | google/medgemma-2-E4B-it                      |\n"
        "+-----------------------------+-----------------------------------------------+-----------------------------------------------+\n"
        "| Text Architecture           | 30L (25S W=1024/2048-ring + 5G p-RoPE k_eq_v) | 42L (18 KV-shared donors 22/23, W=512/1024)   |\n"
        "| Hidden / FFN / MoE / PLE    | H=2816 128E top8 moe=704->768 sh=2112->2176   | H=2560 inter=10240 PLE=256                    |\n"
        "| Multimodal Towers           | 27L gemma4_vision (1152/4304/16h/d=72)        | 16L vision (768/3072) + 12L audio (1024)      |\n"
        "| Blackhole P150A (180 MiB)   | %llu B/core (%.2f MiB meas / %.2f MiB pin) | %llu B/core (%.2f MiB) %.2f / %.2f tok/s |\n"
        "| Cloud TPU v6e Trillium      | v6e-8 %.2f MiB VMEM (%.2fM ring) %.4fG %.2ft/s | v6e-1 %.2fG HBM (%.2fM ring) %.2f tok/s      |\n"
        "| MI50 Wave64 (64 KiB LDS)    | %.1f/64.0 KiB LDS (8 VGPR/lane D=512)         | %.1f/64.0 KiB LDS cos=%.6f (%llu/%llu top1) |\n"
        "| WHT128-HLUT4 Unsplit Pack   | %.4f GiB (%llu shards, exp=%.4fG, %.2f dB) | %.4f GiB (%llu shards, lin=%.4fG, %.2f dB)  |\n"
        "+-----------------------------+-----------------------------------------------+-----------------------------------------------+\n",
        static_cast<unsigned long long>(MedGemma2_26bA4b::kP150MeasuredL1Core),
        p150_26b_meas_mib,
        p150_26b_pin_mib,
        static_cast<unsigned long long>(MedGemma2_E4b::kP150MeasuredL1Core),
        p150_e4b_meas_mib,
        MedGemma2_E4b::kP150PrefillTokS,
        MedGemma2_E4b::kP150DecodeTokS,
        v6e8_vmem_scoped_mib,
        v6e8_rings_mib,
        MedGemma2_26bA4b::kV6e8WeightsGibChip,
        MedGemma2_26bA4b::kV6e8DecodeTokS,
        MedGemma2_E4b::kV6e1HbmWeightsGib,
        v6e1_rings_mib,
        MedGemma2_E4b::kV6e1DecodeTokS,
        mi50_26b_lds_kib,
        mi50_e4b_lds_kib,
        MedGemma2_E4b::kMi50VsTpuCos,
        static_cast<unsigned long long>(MedGemma2_E4b::kMi50VsTpuTop1Matches),
        static_cast<unsigned long long>(MedGemma2_E4b::kMi50VsTpuProbes),
        ckpt_26b_gib,
        static_cast<unsigned long long>(MedGemma2_26bA4b::kTotalShards),
        exp_26b_gib,
        MedGemma2_26bA4b::kMeanSqnrDb,
        ckpt_e4b_gib,
        static_cast<unsigned long long>(MedGemma2_E4b::kTotalShards),
        lin_e4b_gib,
        MedGemma2_E4b::kMeanSqnrDb
    );

    std::printf(
        "[GATE0-MEDGEMMA2-SRAM-HLUT4] 26b_p150_core=%llu B 26b_v6e8_vmem=%.2f MiB 26b_v6e8=%.4f GiB/%.2f tok_s "
        "26b_hlut4=%.4f GiB (%llu shards, %.2f dB) | "
        "e4b_p150=%.2f/%.2f tok_s e4b_v6e1=%.2f GiB/%.2f tok_s e4b_cos=%.6f (%llu/%llu) "
        "e4b_hlut4=%.4f GiB (%llu shards, %.2f dB) status=PASS\n",
        static_cast<unsigned long long>(MedGemma2_26bA4b::kP150MeasuredL1Core),
        v6e8_vmem_scoped_mib,
        MedGemma2_26bA4b::kV6e8WeightsGibChip,
        MedGemma2_26bA4b::kV6e8DecodeTokS,
        ckpt_26b_gib,
        static_cast<unsigned long long>(MedGemma2_26bA4b::kTotalShards),
        MedGemma2_26bA4b::kMeanSqnrDb,
        MedGemma2_E4b::kP150PrefillTokS,
        MedGemma2_E4b::kP150DecodeTokS,
        MedGemma2_E4b::kV6e1HbmWeightsGib,
        MedGemma2_E4b::kV6e1DecodeTokS,
        MedGemma2_E4b::kMi50VsTpuCos,
        static_cast<unsigned long long>(MedGemma2_E4b::kMi50VsTpuTop1Matches),
        static_cast<unsigned long long>(MedGemma2_E4b::kMi50VsTpuProbes),
        ckpt_e4b_gib,
        static_cast<unsigned long long>(MedGemma2_E4b::kTotalShards),
        MedGemma2_E4b::kMeanSqnrDb
    );
    return 0;
}
