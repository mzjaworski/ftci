//
// Copyright (C) 2026 Mateusz Jaworski
//
// Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
// which can be found in the LICENSE.txt file.
//

#ifndef FTCI_RANGE_HPP
#define FTCI_RANGE_HPP

#include <stdexcept>
#include <algorithm>
#include <limits>
#include <vector>
#include <ranges>
#include <tuple>

namespace mz::ftci::utils::range {

    /**
    * Checks if all intervals have the same dimensionality
    * @param intervals
    */
    template <typename T> requires std::is_arithmetic_v<T>
    inline bool uniform_dimensions(const std::vector<std::tuple<std::vector<T>, std::vector<T>>>& intervals) {
        // did we get anything in?
        if (intervals.empty())
            throw std::runtime_error("no intervals provided");

        // get dimensions of the first interval
        const size_t dimension_count = std::get<0>(intervals[0]).size();

        // see if all entries match size of the first interval
        return std::all_of(intervals.cbegin(), intervals.cend(), [dimension_count](const auto& interval) {
            const auto& [lower_bound, upper_bound] = interval;
            return lower_bound.size() == dimension_count && upper_bound.size() == dimension_count;
        });
    }

    /**
    * Checks if data represents a valid range
    * @param data
    */
    template <typename T> requires std::is_arithmetic_v<T>
    inline bool valid_range(const std::tuple<std::vector<T>, std::vector<T>>& data) {
        // are all sizes of the same shape?
        if (!uniform_dimensions<T>({data}))
            throw std::runtime_error("inconsistent dimensionality of the intervals");

        // bind for convenience
        const auto& [lower_bound, upper_bound] = data;

        // does any dimension has an invalid overlap?
        return std::ranges::any_of(std::views::iota(static_cast<std::size_t>(0), lower_bound.size()), [&](const std::size_t index) -> bool {
            return lower_bound[index] <= upper_bound[index];
        });
    }

    /**
    * Maps specified function to lhs and rhs returning new range
    * @param lhs
    * @param rhs
    * @param function
    */
    template <typename T, typename R> requires std::is_arithmetic_v<T>
    inline std::tuple<std::vector<R>, std::vector<R>> map_function(const std::tuple<std::vector<T>, std::vector<T>>& lhs, const std::tuple<std::vector<T>, std::vector<T>>& rhs, const std::function<R(T, T)>& function) {
        // are all sizes of the same shape?
        if (!uniform_dimensions<T>({lhs, rhs}))
            throw std::runtime_error("inconsistent dimensionality of the intervals");

        // bind for convenience
        const auto& [l_lb, l_ub] = lhs;
        const auto& [r_lb, r_ub] = rhs;

        // vectors to store results
        std::vector<R> final_lb;
        std::vector<R> final_ub;

        // reserve sufficient amount o memory
        final_lb.reserve(l_lb.size());
        final_ub.reserve(l_ub.size());

        // apply specified function
        std::transform(l_lb.cbegin(), l_lb.cend(), r_lb.cbegin(), std::back_inserter(final_lb), function);
        std::transform(l_ub.cbegin(), l_ub.cend(), r_ub.cbegin(), std::back_inserter(final_ub), function);

        return std::make_tuple(final_lb, final_ub);
    }

    /**
    * Maps specified lb_function to lb of lhs and rhs, similarly ub_function maps to ub of lhs and rhs
    * @param lhs
    * @param rhs
    * @param lb_function
    * @param ub_function
    */
    template <typename T, typename R> requires std::is_arithmetic_v<T>
    inline std::tuple<std::vector<R>, std::vector<R>> map_function(const std::tuple<std::vector<T>, std::vector<T>>& lhs, const std::tuple<std::vector<T>, std::vector<T>>& rhs, const std::function<R(T, T)>& lb_function, const std::function<R(T, T)>& ub_function) {
        // are all sizes of the same shape?
        if (!uniform_dimensions<T>({lhs, rhs}))
            throw std::runtime_error("inconsistent dimensionality of the intervals");

        // bind for convenience
        const auto& [l_lb, l_ub] = lhs;
        const auto& [r_lb, r_ub] = rhs;

        // vectors to store results
        std::vector<R> final_lb;
        std::vector<R> final_ub;

        // reserve sufficient amount of memory
        final_lb.reserve(l_lb.size());
        final_ub.reserve(l_ub.size());

        // apply specified function
        std::transform(l_lb.cbegin(), l_lb.cend(), r_lb.cbegin(), std::back_inserter(final_lb), lb_function);
        std::transform(l_ub.cbegin(), l_ub.cend(), r_ub.cbegin(), std::back_inserter(final_ub), ub_function);

        return std::make_tuple(final_lb, final_ub);
    }

    /**
    * Adds rhs to lhs
    * @param lhs
    * @param rhs
    */
    template <typename T> requires std::is_arithmetic_v<T>
    inline std::tuple<std::vector<T>, std::vector<T>> add(const std::tuple<std::vector<T>, std::vector<T>>& lhs, const std::tuple<std::vector<T>, std::vector<T>>& rhs) {
        const auto& result = map_function<T, T>(lhs, rhs, [](const T& lhs, const T& rhs) -> T { return lhs + rhs; });

        // verify resulting range if R is not boolean=
        if (!valid_range<T>(result))
            throw std::runtime_error("operation resulted in an invalid range!");

        return result;
    }

    /**
    * Subtracts rhs from lhs ensuring that results are non-negative
    * @param lhs
    * @param rhs
    */
    template <typename T> requires std::is_arithmetic_v<T>
    inline std::tuple<std::vector<T>, std::vector<T>> subtract(const std::tuple<std::vector<T>, std::vector<T>>& lhs, const std::tuple<std::vector<T>, std::vector<T>>& rhs) {
        const auto& result = map_function<T, T>(lhs, rhs, [](const T& lhs, const T& rhs) -> T { return std::max(lhs - rhs, static_cast<T>(0)); });

        // verify resulting range if R is not boolean=
        if (!valid_range<T>(result))
            throw std::runtime_error("operation resulted in an invalid range!");

        return result;
    }

    /**
    * Checks if rhs is equal to lhs
    * @param lhs
    * @param rhs
    */
    template <typename T> requires std::is_arithmetic_v<T>
    inline bool equal(const std::tuple<std::vector<T>, std::vector<T>>& lhs, const std::tuple<std::vector<T>, std::vector<T>>& rhs) {
        const auto& [lb, ub] = map_function<T, bool>(lhs, rhs, [](const T& lhs, const T& rhs) -> bool { return lhs == rhs; });
        return std::ranges::all_of(lb, std::identity{}) && std::ranges::all_of(ub, std::identity{});
    }

    /**
    * Checks if rhs is contained in lhs
    * @param lhs
    * @param rhs
    */
    template <typename T> requires std::is_arithmetic_v<T>
    inline bool contained(const std::tuple<std::vector<T>, std::vector<T>>& lhs, const std::tuple<std::vector<T>, std::vector<T>>& rhs) {
        constexpr auto lb_function = [](const T& lhs, const T& rhs) -> bool { return lhs <= rhs; };
        constexpr auto ub_function = [](const T& lhs, const T& rhs) -> bool { return lhs >= rhs; };
        const auto& [lb, ub] = map_function<T, bool>(lhs, rhs, lb_function, ub_function);
        return std::ranges::all_of(lb, std::identity{}) && std::ranges::all_of(ub, std::identity{});
    }

    /**
    * Computes intersection (minimum overlapping interval)
    * @param intervals
    */
    template <typename T> requires std::is_arithmetic_v<T>
    inline std::tuple<std::vector<T>, std::vector<T>> intersection(const std::vector<std::tuple<std::vector<T>, std::vector<T>>>& intervals) {

        // are all sizes of the same shape?
        if (!uniform_dimensions<T>(intervals))
            throw std::runtime_error("inconsistent dimensionality of the intervals");

        // get dimensions of the first interval
        const size_t dimension_count = std::get<0>(intervals[0]).size();

        // vectors to store the maximum start and minimum end for each dimension
        std::vector<T> final_lb(dimension_count, std::numeric_limits<T>::min());
        std::vector<T> final_ub(dimension_count, std::numeric_limits<T>::max());

        // update intervals
        std::for_each(intervals.cbegin(), intervals.cend(), [&](const auto& interval) {
            const auto& [lower_bound, upper_bound] = interval;

            std::transform(lower_bound.cbegin(), lower_bound.cend(), final_lb.cbegin(), final_lb.begin(), [](const T& a, const T& b) -> T { return std::max(a, b); });
            std::transform(upper_bound.cbegin(), upper_bound.cend(), final_ub.cbegin(), final_ub.begin(), [](const T& a, const T& b) -> T { return std::min(a, b); });
        });

        // create result object
        const auto& result = std::make_tuple(final_lb, final_ub);

        // verify resulting range
        if (!valid_range<T>(result))
            throw std::runtime_error("operation resulted in an invalid range!");

        return result;
    }

    /**
     * Removes 1st dimension in the range
     * @param input
     */
    template <typename T> requires std::is_arithmetic_v<T>
    inline std::tuple<std::vector<T>, std::vector<T>> squish_front(const std::tuple<std::vector<T>, std::vector<T>>& input) {
        const auto& [lower_bound, upper_bound] = input;

        // Check if both vectors have at least one entry
        if (lower_bound.empty() || upper_bound.empty())
            throw std::runtime_error("range must be at least 1D");

        // create new vectors, excluding the first element
        const std::vector<T> new_start(lower_bound.cbegin() + 1, lower_bound.cend());
        const std::vector<T> new_end(upper_bound.cbegin() + 1, upper_bound.cend());

        return std::make_tuple(new_start, new_end);
    }

    /**
     * Creates range representing all valid indices of the tensor
     * @param data
     */
    template <typename T> requires std::is_arithmetic_v<T>
    inline std::tuple<std::vector<T>, std::vector<T>> full_span(const torch::Tensor& data) {
        const std::vector<T> shape = data.sizes().vec();

        // verify tensor shape
        if (shape.empty())
            throw std::runtime_error("tensor cannot be empty");

        // create vectors to store data
        std::vector<T> lower_bound(shape.size(), 0);
        std::vector<T> upper_bound; upper_bound.reserve(shape.size());

        // populate upper_bound
        for (const auto& dim_size: shape) {
            upper_bound.push_back(dim_size - 1);
        }

        return std::make_tuple(lower_bound, upper_bound);
    }

    /**
     * Maps specified index_range to PyTorch slices
     * @param index_range
     */
    template <typename T> requires std::is_arithmetic_v<T>
    inline std::vector<torch::indexing::TensorIndex> to_slices(const std::tuple<std::vector<T>, std::vector<T>>& index_range) {
        const auto& [lower_bound, upper_bound] = index_range;

        // vector of pytorch slices (that's how you index in LibTorch)
        std::vector<torch::indexing::TensorIndex> slices;
        slices.reserve(lower_bound.size());

        // generate slices
        std::ranges::for_each(std::views::iota(static_cast<std::size_t>(0), lower_bound.size()), [&](const auto& index) -> void {
            slices.push_back(torch::indexing::Slice(lower_bound[index], upper_bound[index] + 1)); // apparently TensorIndex does not like being constructed in place
        });

        return slices;
    }

}

#endif
