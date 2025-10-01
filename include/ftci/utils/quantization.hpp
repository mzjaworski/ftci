#ifndef FTCI_QUANTIZATION_HPP
#define FTCI_QUANTIZATION_HPP

#include <concepts>
#include <cmath>

namespace mz::ftci::utils::quantization {

    inline std::floating_point auto deterministic(const std::floating_point auto value, const std::floating_point auto step = 0.5f) {
        return std::round(value / step) * step;
    }

}

namespace mz::ftci::utils {

    inline bool has_fraction(const std::floating_point auto value, const std::floating_point auto eps = 1e-6f) {
        return std::fabs(value - std::round(value)) > eps;
    }

}

#endif