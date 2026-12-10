#pragma once

#include <AK/SoundEngine/Common/AkCommonDefs.h>
#include <AK/SoundEngine/Common/IAkPluginMemAlloc.h>
#include "../OKConvolutionConfig.h"
#include "OKConvolutionMediaFormat.h"
#include "pffft.h"

struct IRSlotInfo
{
    AkUInt32 uSampleRate    = 0;
    AkUInt32 uNumChannels   = 0;
    AkUInt32 uNumFrames     = 0;
    AkUInt32 uNumPartitions = 0;

    bool IsLoaded() const
    {
        return uNumChannels > 0 && uNumFrames > 0 && uNumPartitions > 0;
    }
};

class ConvolutionEngine
{
public:
    static constexpr AkUInt32 kMaxIRSlots = OKConvolutionConfig::MaxIRSlots;

    ConvolutionEngine() = default;
    ~ConvolutionEngine() = default;

    AKRESULT Init(
        AK::IAkPluginMemAlloc* in_pAllocator,
        AkUInt32 in_uBlockSize = 512,
        AkUInt32 in_uNumChannels = 2,
        AkUInt32 in_uSampleRate = 48000);

    void Term(AK::IAkPluginMemAlloc* in_pAllocator);
    void Reset();

    // Partitions and FFTs an OKIR blob into a slot; null or zero size clears it.
    AKRESULT SetIRSlot(AkUInt32 in_uSlotIndex, const AkUInt8* in_pData, AkUInt32 in_uDataSize);
    void ClearIRSlot(AkUInt32 in_uSlotIndex);

    // Switches active IR slot with a linear crossfade (<= 0 ms snaps immediately).
    void SetActiveIR(AkUInt32 in_uSlotIndex, AkReal32 in_fFadeTimeMs);
    void SetActiveSlot(AkUInt32 in_uSlotIndex);
    AkUInt32 GetActiveSlot() const { return m_uActiveSlot; }
    bool IsCrossfading() const { return m_bIsCrossfading; }

    void Process(AkAudioBuffer* io_pBuffer, float in_fWetGain, float in_fDryGain);

    bool IsSlotLoaded(AkUInt32 in_uSlotIndex) const;
    IRSlotInfo GetIRSlotInfo(AkUInt32 in_uSlotIndex) const;
    AkUInt32 GetFdlCapacity() const { return m_uFdlCapacity; }

private:
    struct IRSlot
    {
        IRSlotInfo info{};

        // Precomputed FFT partitions: [irChannel][partition][N floats, PFFFT ordered real]
        AkReal32* pPartitions = nullptr;

        bool IsLoaded() const
        {
            return pPartitions != nullptr && info.IsLoaded();
        }
    };

    struct ChannelState
    {
        AkReal32* pPrevInput = nullptr; // Previous B input samples
        AkReal32* pFdl       = nullptr; // Circular FDL: [m_uFdlCapacity * m_uFftSize]
        AkUInt32  uFdlHead   = 0;
    };

    AKRESULT EnsureFdlCapacity(AkUInt32 in_uRequiredPartitions);

    void ConvolveSlotToTime(
        const ChannelState& in_channel,
        const IRSlot& in_slot,
        AkUInt32 in_uAudioChannel,
        AkReal32* out_pWetBlock) const;

    void ProcessChannelBlock(
        ChannelState& io_channel,
        AkUInt32 in_uAudioChannel,
        AkReal32* io_pAudio,
        AkUInt32 in_uValidFrames,
        AkReal32 in_fStartDryGain,
        AkReal32 in_fDryStep,
        AkReal32 in_fStartWetGain,
        AkReal32 in_fWetStep,
        AkUInt32 in_uFadeStartSample) const;

    void FreeAllIRSlots();
    void FreeChannelStates();

    AK::IAkPluginMemAlloc* m_pAllocator = nullptr;

    AkUInt32 m_uBlockSize        = 0; // Partition size B (power of 2 >= 16)
    AkUInt32 m_uFftSize          = 0; // FFT size N = 2B
    AkUInt32 m_uNumAudioChannels = 0;
    AkUInt32 m_uSampleRate       = 48000;
    AkUInt32 m_uFdlCapacity      = 0; // Max partition count across loaded slots
    AkUInt32 m_uLoadedSlotCount  = 0;

    // Crossfade state (advanced once per Process() for multi-channel phase lock).
    AkUInt32 m_uActiveSlot         = 0;
    AkUInt32 m_uOutgoingSlot       = 0;
    bool     m_bIsCrossfading      = false;
    AkUInt32 m_uFadeSamplesElapsed = 0;
    AkUInt32 m_uFadeTotalSamples   = 0;

    // Queued 3rd slot if retargeted mid-fade (caps CPU at 2 active convolutions).
    bool     m_bHasPendingSlot     = false;
    AkUInt32 m_uPendingSlot        = 0;
    AkReal32 m_fPendingFadeTimeMs  = 100.0f;

    PFFFT_Setup* m_pFftSetup = nullptr;

    // Reusable aligned scratch buffers (size N for FFT/time, size B for wet).
    AkReal32* m_pTimeBuf  = nullptr;
    AkReal32* m_pAccumFft = nullptr;
    AkReal32* m_pWorkBuf  = nullptr;
    AkReal32* m_pWetBufA  = nullptr;
    AkReal32* m_pWetBufB  = nullptr;

    IRSlot m_slots[kMaxIRSlots]{};
    ChannelState* m_pChannels = nullptr;

    AkReal32 m_fPrevDryGain  = 0.0f;
    AkReal32 m_fPrevWetGain  = 1.0f;
    bool     m_bHasPrevGains = false;
};