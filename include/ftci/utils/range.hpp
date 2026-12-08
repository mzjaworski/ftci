//
// Copyright (C) 2026 Mateusz Jaworski
//
// Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
// which can be found in the LICENSE.txt file.
//

/**
 * @file
 * @brief helpers for working with inclusive bounds and tensor slices.
 */

#ifndef FTCI_RANGE_HPP
#define FTCI_RANGE_HPP

#include <stdexcept>
#include <algorithm>
#include <limits>
#include <vector>
#include <ranges>
#include <tuple>

/**
 * @brief operates on ranges represented by pairs of bound vectors.
 *
 * a range contains the inclusive lower bounds followed by the inclusive upper
 * bounds. matching entries in the two vectors describe one dimension.
 */
namespace mz::ftci::utils::range {

    /**
     * @brief checks whether all bound vectors have the same length.
     * @tparam T arithmetic type of each bound
     * @param intervals ranges whose dimensionality to compare
     * @return true if both vectors in every range match the length of the
     * first lower bound vector
     * @throws std::runtime_error if no ranges are supplied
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
     * @brief checks whether at least one dimension has ordered bounds.
     * @tparam T arithmetic type of each bound
     * @param data pair of inclusive bound vectors to check
     * @return true if any lower bound is less than or equal to its upper bound
     * @throws std::runtime_error if the bound vectors have different lengths
     *
     * a range with no dimensions returns false.
     */
    template <typename T> requires std::is_arithmetic_v<T>
    inline bool valid_range(const std::tuple<std::vector<T>, std::vector<T>>& data) {
        // are all sizes of the same shape?
        if (!uniform_dimensions<T>({data}))
            throw std::runtime_error("inconsistent dimensionality of the intervals");

        // bind for convenience
        const auto& [lower_bound, upper_bound] = data;

        return std::ranges::any_of(std::views::iota(static_cast<std::size_t>(0), lower_bound.size()), [&](const std::size_t index) -> bool {
            return lower_bound[index] <= upper_bound[index];
        });
    }

    /**
     * @brief applies a binary function to corresponding bounds of two ranges.
     * @tparam T arithmetic type of each input bound
     * @tparam R type of each transformed bound
     * @param lhs range supplying the first arguments
     * @param rhs range supplying the second arguments
     * @param function operation applied to each pair of lower bounds and
     * each pair of upper bounds
     * @return transformed lower and upper bound vectors
     * @throws std::runtime_error if the bound vectors have different lengths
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

        // reserve space for the result bounds
        final_lb.reserve(l_lb.size());
        final_ub.reserve(l_ub.size());

        // apply specified function
        std::transform(l_lb.cbegin(), l_lb.cend(), r_lb.cbegin(), std::back_inserter(final_lb), function);
        std::transform(l_ub.cbegin(), l_ub.cend(), r_ub.cbegin(), std::back_inserter(final_ub), function);

        return std::make_tuple(final_lb, final_ub);
    }

    /**
     * @brief applies separate binary functions to the lower and upper bounds.
     * @tparam T arithmetic type of each input bound
     * @tparam R type of each transformed bound
     * @param lhs range supplying the first arguments
     * @param rhs range supplying the second arguments
     * @param lb_function operation applied to each pair of lower bounds
     * @param ub_function operation applied to each pair of upper bounds
     * @return transformed lower and upper bound vectors
     * @throws std::runtime_error if the bound vectors have different lengths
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
     * @brief adds corresponding lower bounds and corresponding upper bounds.
     * @tparam T arithmetic type of each bound
     * @param lhs first range
     * @param rhs second range
     * @return pair of bound vectors containing the sums
     * @throws std::runtime_error if the bound vectors have different lengths
     * or the result fails valid_range()
     */
    template <typename T> requires std::is_arithmetic_v<T>
    inline std::tuple<std::vector<T>, std::vector<T>> add(const std::tuple<std::vector<T>, std::vector<T>>& lhs, const std::tuple<std::vector<T>, std::vector<T>>& rhs) {
        const auto& result = map_function<T, T>(lhs, rhs, [](const T& lhs, const T& rhs) -> T { return lhs + rhs; });

        if (!valid_range<T>(result))
            throw std::runtime_error("operation resulted in an invalid range!");

        return result;
    }

    /**
     * @brief subtracts corresponding bounds and clamps each difference at zero.
     * @tparam T arithmetic type of each bound
     * @param lhs range to subtract from
     * @param rhs range of offsets to subtract
     * @return pair of bound vectors containing the clamped differences
     * @throws std::runtime_error if the bound vectors have different lengths
     * or the result fails valid_range()
     *
     * the clamp follows the subtraction. a subtraction evaluated in an
     * unsigned type can wrap before it is clamped.
     */
    template <typename T> requires std::is_arithmetic_v<T>
    inline std::tuple<std::vector<T>, std::vector<T>> subtract(const std::tuple<std::vector<T>, std::vector<T>>& lhs, const std::tuple<std::vector<T>, std::vector<T>>& rhs) {
        const auto& result = map_function<T, T>(lhs, rhs, [](const T& lhs, const T& rhs) -> T { return std::max(lhs - rhs, static_cast<T>(0)); });

        if (!valid_range<T>(result))
            throw std::runtime_error("operation resulted in an invalid range!");

        return result;
    }

    /**
     * @brief compares corresponding bounds for exact equality.
     * @tparam T arithmetic type of each bound
     * @param lhs first range
     * @param rhs second range
     * @return true if all lower bounds match and all upper bounds match
     * @throws std::runtime_error if the bound vectors have different lengths
     */
    template <typename T> requires std::is_arithmetic_v<T>
    inline bool equal(const std::tuple<std::vector<T>, std::vector<T>>& lhs, const std::tuple<std::vector<T>, std::vector<T>>& rhs) {
        const auto& [lb, ub] = map_function<T, bool>(lhs, rhs, [](const T& lhs, const T& rhs) -> bool { return lhs == rhs; });
        return std::ranges::all_of(lb, std::identity{}) && std::ranges::all_of(ub, std::identity{});
    }

    /**
     * @brief checks containment by comparing bounds in each dimension.
     * @tparam T arithmetic type of each bound
     * @param lhs range to test as the enclosing range
     * @param rhs range to test for containment
     * @return true if each lower bound of `lhs` is at most the corresponding
     * bound of `rhs` and each upper bound of `lhs` is at least that of `rhs`
     * @throws std::runtime_error if the bound vectors have different lengths
     */
    template <typename T> requires std::is_arithmetic_v<T>
    inline bool contained(const std::tuple<std::vector<T>, std::vector<T>>& lhs, const std::tuple<std::vector<T>, std::vector<T>>& rhs) {
        constexpr auto lb_function = [](const T& lhs, const T& rhs) -> bool { return lhs <= rhs; };
        constexpr auto ub_function = [](const T& lhs, const T& rhs) -> bool { return lhs >= rhs; };
        const auto& [lb, ub] = map_function<T, bool>(lhs, rhs, lb_function, ub_function);
        return std::ranges::all_of(lb, std::identity{}) && std::ranges::all_of(ub, std::identity{});
    }

    /**
     * @brief combines ranges by taking the largest lower and smallest upper bounds.
     * @tparam T arithmetic type of each bound
     * @param intervals ranges to combine
     * @return pair of bound vectors containing the resulting limits
     * @throws std::runtime_error if no ranges are supplied, the bound vectors
     * have different lengths, or the result fails valid_range()
     *
     * the lower bounds start at `std::numeric_limits<T>::min()` and the upper
     * bounds start at `std::numeric_limits<T>::max()`. for floating point
     * types, this gives the lower bounds a positive floor.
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
     * @brief removes the first dimension from a range.
     * @tparam T arithmetic type of each bound
     * @param input pair of bound vectors from which to remove the first entries
     * @return copies of both vectors with their first entries removed
     * @throws std::runtime_error if either bound vector is empty
     */
    template <typename T> requires std::is_arithmetic_v<T>
    inline std::tuple<std::vector<T>, std::vector<T>> squish_front(const std::tuple<std::vector<T>, std::vector<T>>& input) {
        const auto& [lower_bound, upper_bound] = input;

        // check that both vectors have at least one entry
        if (lower_bound.empty() || upper_bound.empty())
            throw std::runtime_error("range must be at least 1D");

        // create new vectors, excluding the first element
        const std::vector<T> new_start(lower_bound.cbegin() + 1, lower_bound.cend());
        const std::vector<T> new_end(upper_bound.cbegin() + 1, upper_bound.cend());

        return std::make_tuple(new_start, new_end);
    }

    /**
     * @brief constructs bounds spanning the shape of a tensor.
     * @tparam T element type of the tensor's size vector, `int64_t`
     * @param data tensor whose dimensions determine the bounds
     * @return lower bounds of zero and upper bounds equal to each dimension's
     * size minus one
     * @throws std::runtime_error if the tensor has no dimensions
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
     * @brief converts inclusive bounds to tensor slices with exclusive stops.
     * @tparam T bound type accepted by libtorch slice indices
     * @param index_range pair of lower and upper bound vectors
     * @return one tensor index per dimension, with the lower bound as the
     * start and the upper bound plus one as the stop
     * @pre the bound vectors have matching lengths and each upper bound can
     * be incremented to a representable stop index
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
