//
// Copyright (C) 2026 Mateusz Jaworski
//
// Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
// which can be found in the LICENSE.txt file.
//

#include "../../include/ftci/storage/index_range.hpp"
#include "../../include/ftci/utils/range.hpp"

template <typename T> requires std::is_arithmetic_v<T>
std::string serialize(const std::vector<T>& vec) {
    std::ostringstream output;

    output << "[";
    for (std::size_t i = 0; i < vec.size(); ++i) {
        output << std::to_string(vec[i]);
        if (i < vec.size() - 1) {
            output << ", ";
        }
    }
    output << "]";

    return output.str();
}

mz::ftci::storage::index_range::index_range(const std::vector<int64_t>& lower_bound, const std::vector<int64_t>& upper_bound): lower_bound(lower_bound), upper_bound(upper_bound) {}

mz::ftci::storage::index_range::index_range(const std::tuple<std::vector<int64_t>, std::vector<int64_t>>& data): lower_bound(std::get<0>(data)), upper_bound(std::get<1>(data)) {}

mz::ftci::storage::index_range::index_range(const torch::Tensor& data): index_range(mz::ftci::utils::range::full_span<int64_t>(data)) {}

mz::ftci::storage::index_range::index_range(const std::initializer_list<int64_t>& lower_bound, const std::initializer_list<int64_t>& upper_bound): lower_bound(lower_bound), upper_bound(upper_bound) {}

std::string mz::ftci::storage::index_range::dump() const {
    std::ostringstream output;
    output << "{" << serialize(lower_bound) << ", " << serialize(upper_bound) << "}" << std::endl;
    return output.str();
}

const std::vector<int64_t>& mz::ftci::storage::index_range::lb() const {
    return lower_bound;
}

const std::vector<int64_t>& mz::ftci::storage::index_range::ub() const {
    return upper_bound;
}

mz::ftci::storage::index_range::operator std::vector<torch::indexing::TensorIndex>() const {
    return mz::ftci::utils::range::to_slices<int64_t>(*this);
}

mz::ftci::storage::index_range::operator std::tuple<std::vector<int64_t>, std::vector<int64_t>>() const {
    return std::make_tuple(lower_bound, upper_bound);
}

mz::ftci::storage::index_range mz::ftci::storage::index_range::operator+(const mz::ftci::storage::index_range& other) const {
    return operator+(static_cast<const std::tuple<std::vector<int64_t>, std::vector<int64_t>>>(other));
}

mz::ftci::storage::index_range mz::ftci::storage::index_range::operator+(const std::tuple<std::vector<int64_t>, std::vector<int64_t>>& other) const {
    return mz::ftci::utils::range::add<int64_t>(*this, other);
}

mz::ftci::storage::index_range mz::ftci::storage::index_range::operator-(const mz::ftci::storage::index_range& other) const {
    return operator-(static_cast<const std::tuple<std::vector<int64_t>, std::vector<int64_t>>>(other));
}

mz::ftci::storage::index_range mz::ftci::storage::index_range::operator-(const std::tuple<std::vector<int64_t>, std::vector<int64_t>>& other) const {
    return mz::ftci::utils::range::subtract<int64_t>(*this, other);
}

bool mz::ftci::storage::index_range::operator==(const mz::ftci::storage::index_range& other) const {
    return operator==(static_cast<const std::tuple<std::vector<int64_t>, std::vector<int64_t>>>(other));
}

bool mz::ftci::storage::index_range::operator==(const std::tuple<std::vector<int64_t>, std::vector<int64_t>>& other) const {
    return mz::ftci::utils::range::equal<int64_t>(*this, other);
}

bool mz::ftci::storage::index_range::operator!=(const mz::ftci::storage::index_range& other) const {
    return !operator==(other);
}

bool mz::ftci::storage::index_range::operator!=(const std::tuple<std::vector<int64_t>, std::vector<int64_t>>& other) const {
    return !operator==(other);
}
