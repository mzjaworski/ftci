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

    /**
     * @brief describes a region of a tensor with inclusive bounds.
     *
     * store one lower and upper index per dimension. conversion to tensor slices
     * uses the interval `[lower, upper + 1)` on each axis. arithmetic and
     * comparisons pair corresponding bounds and require matching dimensions.
     */
    class index_range {
        public:
            /// creates a range with no stored dimensions.
            index_range() = default;

            /**
             * @brief copies a pair of bound vectors.
             * @param lower_bound inclusive lower index for each dimension
             * @param upper_bound inclusive upper index for each dimension
             */
            index_range(const std::vector<int64_t>& lower_bound, const std::vector<int64_t>& upper_bound);

            /**
             * @brief creates a range from lists of bounds.
             * @param lower_bound inclusive lower index for each dimension
             * @param upper_bound inclusive upper index for each dimension
             */
            index_range(const std::initializer_list<int64_t>& lower_bound, const std::initializer_list<int64_t>& upper_bound);

            /**
             * @brief creates a range from a tuple of bounds.
             * @param data inclusive lower bounds followed by inclusive upper bounds
             */
            index_range(const std::tuple<std::vector<int64_t>, std::vector<int64_t>>& data);

            /**
             * @brief creates a range spanning the full tensor shape.
             * @param data tensor whose axis sizes determine the bounds
             *
             * for an axis of length `n`, the lower bound is zero and the upper
             * bound is `n - 1`.
             */
            index_range(const torch::Tensor& data);
            /// destroys the stored bound vectors.
            ~index_range() = default;

            /**
             * @brief formats the range as text.
             * @return the lower and upper bound vectors in display order
             */
            std::string dump() const;

            /**
             * @brief exposes the inclusive lower bounds.
             * @return reference to the lower bound vector
             */
            const std::vector<int64_t>& lb() const;

            /**
             * @brief exposes the inclusive upper bounds.
             * @return reference to the upper bound vector
             */
            const std::vector<int64_t>& ub() const;

            /**
             * @brief converts the bounds to tensor slices.
             * @return one slice per axis with an exclusive upper limit
             */
            operator std::vector<torch::indexing::TensorIndex>() const;

            /**
             * @brief converts the range to a pair of bound vectors.
             * @return lower bounds followed by upper bounds
             */
            operator std::tuple<std::vector<int64_t>, std::vector<int64_t>>() const;

            /**
             * @brief adds the corresponding bounds of two ranges.
             * @param other offsets to add to the lower and upper bounds
             * @return range formed by summing the corresponding bounds
             * @throws std::runtime_error if dimensions differ or no resulting
             * axis has a lower bound at or below its upper bound
             */
            index_range operator+(const index_range& other) const;

            /**
             * @brief adds lower and upper offsets supplied as a tuple.
             * @param other lower offsets followed by upper offsets
             * @return range formed by summing the corresponding bounds
             * @throws std::runtime_error if dimensions differ or no resulting
             * axis has a lower bound at or below its upper bound
             */
            index_range operator+(const std::tuple<std::vector<int64_t>, std::vector<int64_t>>& other) const;

            /**
             * @brief subtracts corresponding bounds and clamps each difference at zero.
             * @param other offsets to subtract from the lower and upper bounds
             * @return range formed by subtracting and clamping each bound
             * @throws std::runtime_error if dimensions differ or no resulting
             * axis has a lower bound at or below its upper bound
             */
            index_range operator-(const index_range& other) const;

            /**
             * @brief subtracts tuple offsets and clamps each difference at zero.
             * @param other lower offsets followed by upper offsets
             * @return range formed by subtracting and clamping each bound
             * @throws std::runtime_error if dimensions differ or no resulting
             * axis has a lower bound at or below its upper bound
             */
            index_range operator-(const std::tuple<std::vector<int64_t>, std::vector<int64_t>>& other) const;

            /**
             * @brief compares the corresponding bounds of two ranges.
             * @param other range to compare
             * @return whether all lower and upper bounds match
             * @throws std::runtime_error if dimensions differ
             */
            bool operator==(const index_range& other) const;

            /**
             * @brief compares the bounds with a supplied tuple.
             * @param other lower bounds followed by upper bounds
             * @return whether all lower and upper bounds match
             * @throws std::runtime_error if dimensions differ
             */
            bool operator==(const std::tuple<std::vector<int64_t>, std::vector<int64_t>>& other) const;

            /**
             * @brief checks whether two ranges have different bounds.
             * @param other range to compare
             * @return whether any lower or upper bound differs
             * @throws std::runtime_error if dimensions differ
             */
            bool operator!=(const index_range& other) const;

            /**
             * @brief checks whether the bounds differ from a supplied tuple.
             * @param other lower bounds followed by upper bounds
             * @return whether any lower or upper bound differs
             * @throws std::runtime_error if dimensions differ
             */
            bool operator!=(const std::tuple<std::vector<int64_t>, std::vector<int64_t>>& other) const;

        private:
            std::vector<int64_t> lower_bound;
            std::vector<int64_t> upper_bound;

    };

}

#endif
