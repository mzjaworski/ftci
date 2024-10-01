#ifndef RANGE_ARITHMETIC_HPP
#define RANGE_ARITHMETIC_HPP

#include <stdexcept>
#include <algorithm>
#include <limits>
#include <vector>
#include <ranges>
#include <tuple>

namespace mz::ftci::utils::range {

    /**
    * Computes intersection (maximum overlapping interval)
    * @param intervals
    */
    template <typename T> requires std::is_arithmetic_v<T>
    inline std::tuple<std::vector<T>, std::vector<T>> intersection(const std::vector<std::tuple<std::vector<T>, std::vector<T>>>& intervals) {

        // did we get anything in?
        if (intervals.empty())
            throw std::runtime_error("no intervals provided");

        // get dimensions of the first interval
        const size_t dimension_count = std::get<0>(intervals[0]).size();

        const bool uniform_size = std::all_of(intervals.cbegin(), intervals.cend(), [dimension_count](const auto& interval) {
            const auto& [lower_bound, upper_bound] = interval;
            return lower_bound.size() == dimension_count && upper_bound.size() == dimension_count;
        });

        // are all sizes of the same shape?
        if (!uniform_size)
            throw std::runtime_error("inconsistent dimensionality of the intervals");

        // vectors to store the maximum start and minimum end for each dimension
        std::vector<T> final_lower_bound(dimension_count, std::numeric_limits<T>::min());
        std::vector<T> final_upper_bound(dimension_count, std::numeric_limits<T>::max());

        // update intervals
        std::for_each(intervals.cbegin(), intervals.cend(), [&](const auto& interval) {
            const auto& [lower_bound, upper_bound] = interval;

            std::transform(lower_bound.cbegin(), lower_bound.cend(), final_lower_bound.cbegin(), final_lower_bound.begin(), [](const T& a, const T& b) -> T { return std::max(a, b); });
            std::transform(upper_bound.cbegin(), upper_bound.cend(), final_upper_bound.cbegin(), final_upper_bound.begin(), [](const T& a, const T& b) -> T { return std::min(a, b); });
        });

        // does any dimension has an invalid overlap?
        const bool invalid_overlap = std::ranges::any_of(std::views::iota(static_cast<std::size_t>(0), final_lower_bound.size()), [&](const std::size_t index) -> bool {
            return final_lower_bound[index] > final_upper_bound[index];
        });

        if (invalid_overlap)
          throw std::runtime_error("invalid overlap");

        // Return the max start and min end as the overlapping period
        return std::make_tuple(final_lower_bound, final_upper_bound);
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
    inline std::tuple<std::vector<T>, std::vector<T>> whole_span(const torch::Tensor& data) {
        const std::vector<T> shape = data.sizes().vec();

        // verify tensor shape
        if (shape.empty())
            throw std::runtime_error("tensor cannot be empty");

        // create vectors to store data
        std::vector<T> lower_bound(shape.size(), 0);
        std::vector<T> upper_bound;

        // populate end vector
        for (const auto& dim_size: shape) {
            upper_bound.push_back(dim_size - 1);
        }

        return std::make_tuple(lower_bound, upper_bound);
    }

}

#endif
