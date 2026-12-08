//
// Copyright (C) 2026 Mateusz Jaworski
//
// Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
// which can be found in the LICENSE.txt file.
//

/**
 * @file
 * @brief activation lookup for tensor instructions.
 */

#ifndef FTCI_MAPPER_HPP
#define FTCI_MAPPER_HPP

#include <torch/torch.h>
#include <unordered_map>
#include <format>
#include <string>
#include <stdexcept>

/**
 * @brief maps numeric and named selectors to functions that apply tensor activations.
 */
namespace mz::ftci::utils::activation_function {

    /// function pointer taking a tensor by const reference and returning a tensor.
    using value_type = torch::Tensor(*)(const torch::Tensor&);

    /**
     * @brief resolves an activation by its numeric selector.
     * @param index activation index, with 0 for `none`, 1 for `relu`, 2 for
     * `tanh`, 3 for `mish`, and 4 for `prelu`
     * @return function pointer for the selected activation
     * @throws std::runtime_error if the index is unsupported
     *
     * `none` returns the input tensor handle. `prelu` uses a fixed slope of
     * 0.25 for negative inputs.
     */
    inline value_type lookup(const std::size_t& index) {
        static const std::unordered_map<std::size_t, value_type> table = {
            {0, [](const torch::Tensor& data) -> torch::Tensor { return data; }},
            {1, [](const torch::Tensor& data) -> torch::Tensor { return torch::relu(data); }},
            {2, [](const torch::Tensor& data) -> torch::Tensor { return torch::tanh(data); }},
            {3, [](const torch::Tensor& data) -> torch::Tensor { return torch::mish(data); }},
            {4, [](const torch::Tensor& data) -> torch::Tensor { const auto weight = torch::tensor(0.25, data.options()); return torch::prelu(data, weight); }}
        };

        const auto it = table.find(index);
        if (it == table.end()) throw std::runtime_error(std::format("could not map specified index '{}' to a valid activation function", index));
        return it->second;
    }

    /**
     * @brief resolves an activation by name.
     * @param name case sensitive name, one of `none`, `relu`, `tanh`,
     * `mish`, or `prelu`
     * @return function pointer for the selected activation
     * @throws std::runtime_error if the name is unsupported
     */
    inline value_type lookup(const std::string& name) {
        static const std::unordered_map<std::string, std::size_t> table = {
            {"none", 0},
            {"relu", 1},
            {"tanh", 2},
            {"mish", 3},
            {"prelu", 4}
        };

        const auto it = table.find(name);
        if (it == table.end()) throw std::runtime_error(std::format("could not map specified name '{}' to an index", name));
        return lookup(it->second);
    }

}

#endif
