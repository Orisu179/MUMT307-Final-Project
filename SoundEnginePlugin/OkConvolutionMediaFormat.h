#pragma once

#include <cstdint>

static constexpr uint32_t kOKIRMediaMagic   = 0x52494B4Fu; // 'OKIR' (little-endian)

// Layout: OKIRMediaHeader followed by planar float channels [ch][numFrames].
struct OKIRMediaHeader
{
    uint32_t magic;
    uint32_t sampleRate;
    uint32_t numChannels; 
    uint32_t numFrames;
};

static_assert(sizeof(OKIRMediaHeader) == 16, "OKIRMediaHeader must be 16 bytes.");
