//
// Copyright (C) 2026 Mateusz Jaworski
//
// Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
// which can be found in the LICENSE.txt file.
//

#ifndef FTCI_MAPPER_HPP
#define FTCI_MAPPER_HPP

#include <torch/torch.h>
#include <unordered_map>
#include <format>
#include <string>
#include <stdexcept>

namespace mz::ftci::utils::activation_function {

    using value_type = torch::Tensor(*)(const torch::Tensor&);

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