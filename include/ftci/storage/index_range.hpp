//
// Copyright (C) 2026 Mateusz Jaworski
//
// Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
// which can be found in the LICENSE.txt file.
//

#ifndef FTCI_INPUT_RANGE_HPP
#define FTCI_INPUT_RANGE_HPP

#include <torch/torch.h>

namespace mz::ftci::storage {

    class index_range {
        public:
            index_range() = default;
            index_range(const std::vector<int64_t>& lower_bound, const std::vector<int64_t>& upper_bound);
            index_range(const std::initializer_list<int64_t>& lower_bound, const std::initializer_list<int64_t>& upper_bound);
            index_range(const std::tuple<std::vector<int64_t>, std::vector<int64_t>>& data);
            index_range(const torch::Tensor& data);
            ~index_range() = default;

            std::string dump() const;

            const std::vector<int64_t>& lb() const;
            const std::vector<int64_t>& ub() const;

            operator std::vector<torch::indexing::TensorIndex>() const;
            operator std::tuple<std::vector<int64_t>, std::vector<int64_t>>() const;

            index_range operator+(const index_range& other) const;
            index_range operator+(const std::tuple<std::vector<int64_t>, std::vector<int64_t>>& other) const;

            index_range operator-(const index_range& other) const;
            index_range operator-(const std::tuple<std::vector<int64_t>, std::vector<int64_t>>& other) const;

            bool operator==(const index_range& other) const;
            bool operator==(const std::tuple<std::vector<int64_t>, std::vector<int64_t>>& other) const;

            bool operator!=(const index_range& other) const;
            bool operator!=(const std::tuple<std::vector<int64_t>, std::vector<int64_t>>& other) const;

        private:
            std::vector<int64_t> lower_bound;
            std::vector<int64_t> upper_bound;

    };

}

#endif
