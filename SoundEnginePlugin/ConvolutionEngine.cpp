#include "ConvolutionEngine.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <utility>

namespace
{
    // PFFFT_REAL requires N >= 32 (N = 2B => B >= 16).
    AkUInt32 NextPowerOfTwoMin16(AkUInt32 v)
    {
        if (v <= 16u)
            return 16u;

        --v;
        v |= v >> 1;
        v |= v >> 2;
        v |= v >> 4;
        v |= v >> 8;
        v |= v >> 16;
        return v + 1u;
    }

    // Returns 0 for non-positive/non-finite durations (snap), or >= 1 sample.
    AkUInt32 FadeMsToSamples(AkReal32 in_fFadeTimeMs, AkUInt32 in_uSampleRate)
    {
        if (!std::isfinite(in_fFadeTimeMs) || in_fFadeTimeMs <= 0.0f)
            return 0u;

        const double exactSamples =
            static_cast<double>(in_fFadeTimeMs) * 0.001 * static_cast<double>(in_uSampleRate);

        if (exactSamples <= 1.0)
            return 1u;

        return static_cast<AkUInt32>(std::llround(exactSamples));
    }

    AkReal32* AllocAlignedFloats(size_t in_count)
    {
        AkReal32* ptr = static_cast<AkReal32*>(pffft_aligned_malloc(in_count * sizeof(AkReal32)));
        if (ptr)
        {
            std::memset(ptr, 0, in_count * sizeof(AkReal32));
        }
        return ptr;
    }

    void FreeAlignedFloats(AkReal32*& io_ptr)
    {
        if (io_ptr)
        {
            pffft_aligned_free(io_ptr);
            io_ptr = nullptr;
        }
    }
}

AKRESULT ConvolutionEngine::Init(
    AK::IAkPluginMemAlloc* in_pAllocator,
    AkUInt32 in_uBlockSize,
    AkUInt32 in_uNumChannels,
    AkUInt32 in_uSampleRate)
{
    if (!in_pAllocator || in_uNumChannels == 0)
        return AK_InvalidParameter;

    m_pAllocator          = in_pAllocator;
    m_uBlockSize          = NextPowerOfTwoMin16(in_uBlockSize);
    m_uFftSize            = m_uBlockSize * 2u;
    m_uNumAudioChannels   = in_uNumChannels;
    m_uSampleRate         = (in_uSampleRate > 0) ? in_uSampleRate : 48000u;
    m_uFdlCapacity        = 0;
    m_uLoadedSlotCount    = 0;
    m_uActiveSlot         = 0;
    m_uOutgoingSlot       = 0;
    m_bIsCrossfading      = false;
    m_uFadeSamplesElapsed = 0;
    m_uFadeTotalSamples   = 0;
    m_bHasPendingSlot     = false;
    m_uPendingSlot        = 0;
    m_fPendingFadeTimeMs  = 100.0f;
    m_bHasPrevGains       = false;

    m_pFftSetup = pffft_new_setup(static_cast<int>(m_uFftSize), PFFFT_REAL);
    if (!m_pFftSetup)
        return AK_InsufficientMemory;

    m_pTimeBuf  = AllocAlignedFloats(m_uFftSize);
    m_pAccumFft = AllocAlignedFloats(m_uFftSize);
    m_pWorkBuf  = AllocAlignedFloats(m_uFftSize);
    m_pWetBufA  = AllocAlignedFloats(m_uBlockSize);
    m_pWetBufB  = AllocAlignedFloats(m_uBlockSize);
    if (!m_pTimeBuf || !m_pAccumFft || !m_pWorkBuf || !m_pWetBufA || !m_pWetBufB)
    {
        Term(in_pAllocator);
        return AK_InsufficientMemory;
    }

    m_pChannels = static_cast<ChannelState*>(
        AK_PLUGIN_ALLOC(m_pAllocator, sizeof(ChannelState) * m_uNumAudioChannels)
    );
    if (!m_pChannels)
    {
        Term(in_pAllocator);
        return AK_InsufficientMemory;
    }

    for (AkUInt32 ch = 0; ch < m_uNumAudioChannels; ++ch)
    {
        m_pChannels[ch] = ChannelState{};
        m_pChannels[ch].pPrevInput = AllocAlignedFloats(m_uBlockSize);
        if (!m_pChannels[ch].pPrevInput)
        {
            Term(in_pAllocator);
            return AK_InsufficientMemory;
        }
    }

    return AK_Success;
}

void ConvolutionEngine::Term(AK::IAkPluginMemAlloc* in_pAllocator)
{
    if (in_pAllocator)
        m_pAllocator = in_pAllocator;

    FreeAllIRSlots();
    FreeChannelStates();

    FreeAlignedFloats(m_pTimeBuf);
    FreeAlignedFloats(m_pAccumFft);
    FreeAlignedFloats(m_pWorkBuf);
    FreeAlignedFloats(m_pWetBufA);
    FreeAlignedFloats(m_pWetBufB);

    if (m_pFftSetup)
    {
        pffft_destroy_setup(m_pFftSetup);
        m_pFftSetup = nullptr;
    }

    m_uBlockSize          = 0;
    m_uFftSize            = 0;
    m_uNumAudioChannels   = 0;
    m_uFdlCapacity        = 0;
    m_uLoadedSlotCount    = 0;
    m_uActiveSlot         = 0;
    m_uOutgoingSlot       = 0;
    m_bIsCrossfading      = false;
    m_uFadeSamplesElapsed = 0;
    m_uFadeTotalSamples   = 0;
    m_bHasPendingSlot     = false;
    m_uPendingSlot        = 0;
    m_fPendingFadeTimeMs  = 100.0f;
    m_bHasPrevGains       = false;
    m_pAllocator          = nullptr;
}

void ConvolutionEngine::Reset()
{
    m_bHasPrevGains = false;

    // Settle any in-progress or queued crossfade onto the final target slot.
    if (m_bHasPendingSlot)
    {
        m_uActiveSlot     = m_uPendingSlot;
        m_bHasPendingSlot = false;
    }
    m_uOutgoingSlot       = m_uActiveSlot;
    m_bIsCrossfading      = false;
    m_uFadeSamplesElapsed = 0;
    m_uFadeTotalSamples   = 0;

    if (!m_pChannels)
        return;

    const size_t fdlBytes       = static_cast<size_t>(m_uFdlCapacity) * m_uFftSize * sizeof(AkReal32);
    const size_t prevInputBytes = static_cast<size_t>(m_uBlockSize) * sizeof(AkReal32);

    for (AkUInt32 ch = 0; ch < m_uNumAudioChannels; ++ch)
    {
        m_pChannels[ch].uFdlHead = 0;

        if (m_pChannels[ch].pPrevInput && prevInputBytes > 0)
            std::memset(m_pChannels[ch].pPrevInput, 0, prevInputBytes);

        if (m_pChannels[ch].pFdl && fdlBytes > 0)
            std::memset(m_pChannels[ch].pFdl, 0, fdlBytes);
    }
}

AKRESULT ConvolutionEngine::SetIRSlot(AkUInt32 in_uSlotIndex, const AkUInt8* in_pData, AkUInt32 in_uDataSize)
{
    if (!m_pAllocator || !m_pFftSetup || m_uBlockSize == 0)
        return AK_Fail;

    if (in_uSlotIndex >= kMaxIRSlots)
        return AK_InvalidParameter;

    if (!in_pData || in_uDataSize == 0)
    {
        ClearIRSlot(in_uSlotIndex);
        return AK_Success;
    }

    if (in_uDataSize < sizeof(OKIRMediaHeader))
        return AK_InvalidFile;

    OKIRMediaHeader header{};
    std::memcpy(&header, in_pData, sizeof(OKIRMediaHeader));

    if (header.magic != kOKIRMediaMagic)
        return AK_InvalidFile;

    if (header.sampleRate == 0 || header.numChannels == 0 || header.numFrames == 0)
        return AK_InvalidFile;

    const uint64_t totalSamples          = static_cast<uint64_t>(header.numChannels) * static_cast<uint64_t>(header.numFrames);
    const uint64_t payloadBytes          = totalSamples * sizeof(AkReal32);
    const uint64_t availablePayloadBytes = static_cast<uint64_t>(in_uDataSize) - sizeof(OKIRMediaHeader);

    if (payloadBytes == 0 || payloadBytes > availablePayloadBytes)
        return AK_InvalidFile;

    const AkUInt32 uNumPartitions = static_cast<AkUInt32>(
        std::ceil(static_cast<double>(header.numFrames) / static_cast<double>(m_uBlockSize))
    );

    const size_t totalIrFftFloats =
        static_cast<size_t>(header.numChannels) * uNumPartitions * m_uFftSize;

    AkReal32* pNewPartitions = AllocAlignedFloats(totalIrFftFloats);
    if (!pNewPartitions)
        return AK_InsufficientMemory;

    // Zero-pad each B-sample partition to N = 2B and transform to frequency domain.
    const AkUInt8* pPayloadBytes = in_pData + sizeof(OKIRMediaHeader);
    const size_t channelStrideBytes = static_cast<size_t>(header.numFrames) * sizeof(AkReal32);

    for (AkUInt32 irCh = 0; irCh < header.numChannels; ++irCh)
    {
        const AkUInt8* pIrChannelBytes = pPayloadBytes + static_cast<size_t>(irCh) * channelStrideBytes;

        for (AkUInt32 p = 0; p < uNumPartitions; ++p)
        {
            const AkUInt32 startFrame = p * m_uBlockSize;
            const AkUInt32 copyFrames = (std::min)(m_uBlockSize, header.numFrames - startFrame);

            std::memset(m_pTimeBuf, 0, m_uFftSize * sizeof(AkReal32));
            std::memcpy(
                m_pTimeBuf,
                pIrChannelBytes + static_cast<size_t>(startFrame) * sizeof(AkReal32),
                static_cast<size_t>(copyFrames) * sizeof(AkReal32));

            AkReal32* pDestSpectrum = pNewPartitions
                + (static_cast<size_t>(irCh) * uNumPartitions + p) * m_uFftSize;

            pffft_transform_ordered(m_pFftSetup, m_pTimeBuf, pDestSpectrum, m_pWorkBuf, PFFFT_FORWARD);
        }
    }

    const AKRESULT fdlRes = EnsureFdlCapacity(uNumPartitions);
    if (fdlRes != AK_Success)
    {
        FreeAlignedFloats(pNewPartitions);
        return fdlRes;
    }

    IRSlot& slot = m_slots[in_uSlotIndex];
    const bool bWasLoaded = slot.IsLoaded();

    FreeAlignedFloats(slot.pPartitions);
    slot.info.uSampleRate    = header.sampleRate;
    slot.info.uNumChannels   = header.numChannels;
    slot.info.uNumFrames     = header.numFrames;
    slot.info.uNumPartitions = uNumPartitions;
    slot.pPartitions         = pNewPartitions;

    if (!bWasLoaded)
    {
        ++m_uLoadedSlotCount;
    }

    return AK_Success;
}

void ConvolutionEngine::ClearIRSlot(AkUInt32 in_uSlotIndex)
{
    if (in_uSlotIndex >= kMaxIRSlots)
        return;

    IRSlot& slot = m_slots[in_uSlotIndex];
    if (slot.IsLoaded() && m_uLoadedSlotCount > 0)
    {
        --m_uLoadedSlotCount;
    }

    FreeAlignedFloats(slot.pPartitions);
    slot.info = IRSlotInfo{};

    if (m_uLoadedSlotCount == 0)
    {
        Reset();
    }
}

void ConvolutionEngine::SetActiveIR(AkUInt32 in_uSlotIndex, AkReal32 in_fFadeTimeMs)
{
    const AkUInt32 uTargetSlot  = (std::min)(in_uSlotIndex, kMaxIRSlots - 1u);
    const AkUInt32 uFadeSamples = FadeMsToSamples(in_fFadeTimeMs, m_uSampleRate);

    // Snap immediately if fade time is 0 or no IR is loaded.
    if (uFadeSamples == 0u || m_uLoadedSlotCount == 0u)
    {
        m_uActiveSlot         = uTargetSlot;
        m_uOutgoingSlot       = uTargetSlot;
        m_bIsCrossfading      = false;
        m_uFadeSamplesElapsed = 0;
        m_uFadeTotalSamples   = 0;
        m_bHasPendingSlot     = false;
        m_uPendingSlot        = uTargetSlot;
        return;
    }

    if (!m_bIsCrossfading)
    {
        if (uTargetSlot == m_uActiveSlot)
            return;

        m_uOutgoingSlot       = m_uActiveSlot;
        m_uActiveSlot         = uTargetSlot;
        m_uFadeSamplesElapsed = 0;
        m_uFadeTotalSamples   = uFadeSamples;
        m_bIsCrossfading      = true;
        m_bHasPendingSlot     = false;
        return;
    }

    // Already fading into target; cancel any queued slot.
    if (uTargetSlot == m_uActiveSlot)
    {
        m_bHasPendingSlot = false;
        return;
    }

    // Reverse back to outgoing slot, inverting progress for click-free continuity.
    if (uTargetSlot == m_uOutgoingSlot)
    {
        const double alphaOld = (m_uFadeTotalSamples > 0u)
            ? std::clamp(static_cast<double>(m_uFadeSamplesElapsed) / static_cast<double>(m_uFadeTotalSamples), 0.0, 1.0)
            : 1.0;
        const double alphaNew = 1.0 - alphaOld;

        std::swap(m_uOutgoingSlot, m_uActiveSlot);
        m_uFadeTotalSamples   = uFadeSamples;
        m_uFadeSamplesElapsed = static_cast<AkUInt32>(std::llround(alphaNew * static_cast<double>(uFadeSamples)));
        m_bHasPendingSlot     = false;

        if (m_uFadeSamplesElapsed >= m_uFadeTotalSamples)
        {
            m_uOutgoingSlot       = m_uActiveSlot;
            m_bIsCrossfading      = false;
            m_uFadeSamplesElapsed = 0;
            m_uFadeTotalSamples   = 0;
        }
        return;
    }

    // Queue 3rd slot until current fade finishes (caps CPU at 2 active IRs).
    m_bHasPendingSlot    = true;
    m_uPendingSlot       = uTargetSlot;
    m_fPendingFadeTimeMs = in_fFadeTimeMs;
}

void ConvolutionEngine::SetActiveSlot(AkUInt32 in_uSlotIndex)
{
    SetActiveIR(in_uSlotIndex, 0.0f);
}

bool ConvolutionEngine::IsSlotLoaded(AkUInt32 in_uSlotIndex) const
{
    return (in_uSlotIndex < kMaxIRSlots) && m_slots[in_uSlotIndex].IsLoaded();
}

IRSlotInfo ConvolutionEngine::GetIRSlotInfo(AkUInt32 in_uSlotIndex) const
{
    if (in_uSlotIndex >= kMaxIRSlots)
        return IRSlotInfo{};
    return m_slots[in_uSlotIndex].info;
}

AKRESULT ConvolutionEngine::EnsureFdlCapacity(AkUInt32 in_uRequiredPartitions)
{
    if (in_uRequiredPartitions <= m_uFdlCapacity)
        return AK_Success;

    if (!m_pChannels || !m_pAllocator || m_uFftSize == 0)
        return AK_Fail;

    // Allocate all new buffers first to keep existing state intact on OOM.
    AkReal32** ppNewFdls = static_cast<AkReal32**>(
        AK_PLUGIN_ALLOC(m_pAllocator, sizeof(AkReal32*) * m_uNumAudioChannels)
    );
    if (!ppNewFdls)
        return AK_InsufficientMemory;

    std::memset(ppNewFdls, 0, sizeof(AkReal32*) * m_uNumAudioChannels);

    const size_t newFdlFloats = static_cast<size_t>(in_uRequiredPartitions) * m_uFftSize;
    for (AkUInt32 ch = 0; ch < m_uNumAudioChannels; ++ch)
    {
        ppNewFdls[ch] = AllocAlignedFloats(newFdlFloats);
        if (!ppNewFdls[ch])
        {
            for (AkUInt32 i = 0; i < ch; ++i)
            {
                FreeAlignedFloats(ppNewFdls[i]);
            }
            AK_PLUGIN_FREE(m_pAllocator, ppNewFdls);
            return AK_InsufficientMemory;
        }
    }

    // Unroll old circular FDL chronologically into [0 .. oldCap - 1] with head at oldCap.
    const size_t spectrumBytes = static_cast<size_t>(m_uFftSize) * sizeof(AkReal32);
    for (AkUInt32 ch = 0; ch < m_uNumAudioChannels; ++ch)
    {
        ChannelState& channel = m_pChannels[ch];
        if (channel.pFdl && m_uFdlCapacity > 0)
        {
            const AkUInt32 uOldCap  = m_uFdlCapacity;
            const AkUInt32 uOldHead = channel.uFdlHead % uOldCap;

            for (AkUInt32 i = 0; i < uOldCap; ++i)
            {
                const AkUInt32 uSrcIdx = (uOldHead + i) % uOldCap;
                std::memcpy(
                    ppNewFdls[ch] + static_cast<size_t>(i) * m_uFftSize,
                    channel.pFdl + static_cast<size_t>(uSrcIdx) * m_uFftSize,
                    spectrumBytes);
            }

            FreeAlignedFloats(channel.pFdl);
            channel.uFdlHead = uOldCap;
        }
        else
        {
            channel.uFdlHead = 0;
        }

        channel.pFdl = ppNewFdls[ch];
    }

    AK_PLUGIN_FREE(m_pAllocator, ppNewFdls);
    m_uFdlCapacity = in_uRequiredPartitions;
    return AK_Success;
}

void ConvolutionEngine::Process(AkAudioBuffer* io_pBuffer, float in_fWetGain, float in_fDryGain)
{
    if (!io_pBuffer || io_pBuffer->uValidFrames == 0)
        return;

    // Transparent bypass when no IR is loaded.
    if (m_uLoadedSlotCount == 0 || m_uFdlCapacity == 0 || !m_pChannels)
        return;

    const AkUInt32 uChannelsToProcess = (std::min)(io_pBuffer->NumChannels(), m_uNumAudioChannels);
    const AkUInt32 uTotalFrames       = io_pBuffer->uValidFrames;

    // Snap gains on first block to avoid fade-in.
    if (!m_bHasPrevGains)
    {
        m_fPrevDryGain  = in_fDryGain;
        m_fPrevWetGain  = in_fWetGain;
        m_bHasPrevGains = true;
    }

    const AkReal32 fDryStep   = (in_fDryGain - m_fPrevDryGain) / static_cast<AkReal32>(uTotalFrames);
    const AkReal32 fWetStep   = (in_fWetGain - m_fPrevWetGain) / static_cast<AkReal32>(uTotalFrames);

    // Snapshot fade position so all channels share the same envelope.
    const AkUInt32 uBufferFadeStart = m_uFadeSamplesElapsed;

    for (AkUInt32 ch = 0; ch < uChannelsToProcess; ++ch)
    {
        AkReal32* pAudio = io_pBuffer->GetChannel(ch);
        if (!pAudio)
            continue;

        AkUInt32 framesDone = 0;
        while (framesDone < uTotalFrames)
        {
            const AkUInt32 chunkFrames = (std::min)(m_uBlockSize, uTotalFrames - framesDone);

            const AkReal32 fChunkDryStart = m_fPrevDryGain + fDryStep * static_cast<AkReal32>(framesDone);
            const AkReal32 fChunkWetStart = m_fPrevWetGain + fWetStep * static_cast<AkReal32>(framesDone);

            ProcessChannelBlock(
                m_pChannels[ch],
                ch,
                pAudio + framesDone,
                chunkFrames,
                fChunkDryStart,
                fDryStep,
                fChunkWetStart,
                fWetStep,
                uBufferFadeStart + framesDone);

            framesDone += chunkFrames;
        }
    }

    if (m_bIsCrossfading)
    {
        const AkUInt32 uRemaining =
            (m_uFadeSamplesElapsed < m_uFadeTotalSamples)
                ? (m_uFadeTotalSamples - m_uFadeSamplesElapsed)
                : 0u;

        if (uTotalFrames >= uRemaining)
        {
            m_bIsCrossfading      = false;
            m_uOutgoingSlot       = m_uActiveSlot;
            m_uFadeSamplesElapsed = 0;
            m_uFadeTotalSamples   = 0;

            if (m_bHasPendingSlot)
            {
                const AkUInt32 uNextSlot   = m_uPendingSlot;
                const AkReal32 fNextFadeMs = m_fPendingFadeTimeMs;
                m_bHasPendingSlot          = false;
                SetActiveIR(uNextSlot, fNextFadeMs);
            }
        }
        else
        {
            m_uFadeSamplesElapsed += uTotalFrames;
        }
    }

    m_fPrevDryGain = in_fDryGain;
    m_fPrevWetGain = in_fWetGain;
}

void ConvolutionEngine::ConvolveSlotToTime(
    const ChannelState& in_channel,
    const IRSlot& in_slot,
    AkUInt32 in_uAudioChannel,
    AkReal32* out_pWetBlock) const
{
    if (!in_slot.IsLoaded())
    {
        std::memset(out_pWetBlock, 0, static_cast<size_t>(m_uBlockSize) * sizeof(AkReal32));
        return;
    }

    const AkUInt32 uIrCh          = in_uAudioChannel % in_slot.info.uNumChannels;
    const AkUInt32 uNumPartitions = in_slot.info.uNumPartitions;
    const AkReal32* pIrChannelPartitions =
        in_slot.pPartitions + static_cast<size_t>(uIrCh) * uNumPartitions * m_uFftSize;

    // CMAC across partitions in PFFFT ordered real format:
    // [0]=DC, [1]=Nyquist, [2k]=Re(k), [2k+1]=Im(k).
    std::memset(m_pAccumFft, 0, static_cast<size_t>(m_uFftSize) * sizeof(AkReal32));

    for (AkUInt32 p = 0; p < uNumPartitions; ++p)
    {
        const AkUInt32 fdlIdx = (in_channel.uFdlHead + m_uFdlCapacity - p) % m_uFdlCapacity;

        const AkReal32* X = in_channel.pFdl + static_cast<size_t>(fdlIdx) * m_uFftSize;
        const AkReal32* H = pIrChannelPartitions + static_cast<size_t>(p) * m_uFftSize;

        m_pAccumFft[0] += X[0] * H[0];
        m_pAccumFft[1] += X[1] * H[1];

        for (AkUInt32 k = 2; k < m_uFftSize; k += 2)
        {
            const AkReal32 xRe = X[k];
            const AkReal32 xIm = X[k + 1];
            const AkReal32 hRe = H[k];
            const AkReal32 hIm = H[k + 1];

            m_pAccumFft[k]     += xRe * hRe - xIm * hIm;
            m_pAccumFft[k + 1] += xRe * hIm + xIm * hRe;
        }
    }

    pffft_transform_ordered(m_pFftSetup, m_pAccumFft, m_pTimeBuf, m_pWorkBuf, PFFFT_BACKWARD);

    // Overlap-Save: keep alias-free second half [B .. 2B-1] and normalize by 1/N.
    for (AkUInt32 i = 0; i < m_uBlockSize; ++i)
    {
        out_pWetBlock[i] = m_pTimeBuf[m_uBlockSize + i] / static_cast<AkReal32>(m_uFftSize);
    }
}

void ConvolutionEngine::ProcessChannelBlock(
    ChannelState& io_channel,
    AkUInt32 in_uAudioChannel,
    AkReal32* io_pAudio,
    AkUInt32 in_uValidFrames,
    AkReal32 in_fStartDryGain,
    AkReal32 in_fDryStep,
    AkReal32 in_fStartWetGain,
    AkReal32 in_fWetStep,
    AkUInt32 in_uFadeStartSample) const
{
    // Build 2B Overlap-Save window: [prev B samples, current B samples].
    std::memcpy(m_pTimeBuf, io_channel.pPrevInput, static_cast<size_t>(m_uBlockSize) * sizeof(AkReal32));
    std::memcpy(m_pTimeBuf + m_uBlockSize, io_pAudio, static_cast<size_t>(in_uValidFrames) * sizeof(AkReal32));

    if (in_uValidFrames < m_uBlockSize)
    {
        std::memset(
            m_pTimeBuf + m_uBlockSize + in_uValidFrames,
            0,
            static_cast<size_t>(m_uBlockSize - in_uValidFrames) * sizeof(AkReal32));
    }

    std::memcpy(
        io_channel.pPrevInput,
        m_pTimeBuf + m_uBlockSize,
        static_cast<size_t>(m_uBlockSize) * sizeof(AkReal32));

    // Forward FFT into shared circular FDL.
    AkReal32* pCurrentInputFft =
        io_channel.pFdl + static_cast<size_t>(io_channel.uFdlHead) * m_uFftSize;

    pffft_transform_ordered(m_pFftSetup, m_pTimeBuf, pCurrentInputFft, m_pWorkBuf, PFFFT_FORWARD);

    const bool bChunkCrossfading =
        m_bIsCrossfading && (in_uFadeStartSample < m_uFadeTotalSamples);

    AkReal32 fDryGain = in_fStartDryGain;
    AkReal32 fWetGain = in_fStartWetGain;

    if (!bChunkCrossfading)
    {
        ConvolveSlotToTime(io_channel, m_slots[m_uActiveSlot], in_uAudioChannel, m_pWetBufA);

        for (AkUInt32 i = 0; i < in_uValidFrames; ++i)
        {
            const AkReal32 fDrySample = io_pAudio[i];
            const AkReal32 fWetSample = m_pWetBufA[i];

            io_pAudio[i] = fDrySample * fDryGain + fWetSample * fWetGain;

            fDryGain += in_fDryStep;
            fWetGain += in_fWetStep;
        }
    }
    else
    {
        ConvolveSlotToTime(io_channel, m_slots[m_uOutgoingSlot], in_uAudioChannel, m_pWetBufA);
        ConvolveSlotToTime(io_channel, m_slots[m_uActiveSlot],   in_uAudioChannel, m_pWetBufB);

        // Linear crossfade: alpha = (n + 0.5) / totalFadeSamples (double avoids drift).
        const double dAlpha = 1.0 / static_cast<double>(m_uFadeTotalSamples);
        double alpha        = (static_cast<double>(in_uFadeStartSample) + 0.5) * dAlpha;

        const AkUInt32 uRemainingFade = m_uFadeTotalSamples - in_uFadeStartSample;
        const AkUInt32 uFadeFrames    = (std::min)(in_uValidFrames, uRemainingFade);

        for (AkUInt32 i = 0; i < uFadeFrames; ++i)
        {
            const AkReal32 fGainIn  = static_cast<AkReal32>(alpha);
            const AkReal32 fGainOut = 1.0f - fGainIn;

            const AkReal32 fDrySample = io_pAudio[i];
            const AkReal32 fWetSample =
                m_pWetBufA[i] * fGainOut +
                m_pWetBufB[i] * fGainIn;

            io_pAudio[i] = fDrySample * fDryGain + fWetSample * fWetGain;

            fDryGain += in_fDryStep;
            fWetGain += in_fWetStep;

            alpha += dAlpha;
        }

        // Remainder after mid-block fade completion uses target IR at unity.
        for (AkUInt32 i = uFadeFrames; i < in_uValidFrames; ++i)
        {
            const AkReal32 fDrySample = io_pAudio[i];
            const AkReal32 fWetSample = m_pWetBufB[i];

            io_pAudio[i] = fDrySample * fDryGain + fWetSample * fWetGain;

            fDryGain += in_fDryStep;
            fWetGain += in_fWetStep;
        }
    }

    io_channel.uFdlHead = (io_channel.uFdlHead + 1u) % m_uFdlCapacity;
}

void ConvolutionEngine::FreeAllIRSlots()
{
    for (AkUInt32 slot = 0; slot < kMaxIRSlots; ++slot)
    {
        FreeAlignedFloats(m_slots[slot].pPartitions);
        m_slots[slot].info = IRSlotInfo{};
    }

    m_uLoadedSlotCount = 0;
}

void ConvolutionEngine::FreeChannelStates()
{
    if (m_pChannels)
    {
        for (AkUInt32 ch = 0; ch < m_uNumAudioChannels; ++ch)
        {
            FreeAlignedFloats(m_pChannels[ch].pFdl);
            FreeAlignedFloats(m_pChannels[ch].pPrevInput);
        }

        if (m_pAllocator)
        {
            AK_PLUGIN_FREE(m_pAllocator, m_pChannels);
        }
        m_pChannels = nullptr;
    }

    m_uFdlCapacity = 0;
}