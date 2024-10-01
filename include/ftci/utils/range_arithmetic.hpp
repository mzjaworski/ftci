#ifndef RANGE_ARITHMETIC_HPP
#define RANGE_ARITHMETIC_HPP

#include <stdexcept>
#include <algorithm>
#include <cstdint>
#include <limits>
#include <vector>
#include <tuple>

namespace mz::ftci::utils::range_arithmetic {

    /**
    * Computes intersection (maximum overlapping interval)
    * @param index
    */
    template <typename T> requires std::is_arithmetic_v<T>
    std::tuple<std::vector<T>, std::vector<T>> intersection(const std::vector<std::tuple<std::vector<T>, std::vector<T>>>& intervals) {

        // did we get anything in?
        if (intervals.empty())
            throw std::runtime_error("no intervals provided");

        // get dimensions of the first interval
        size_t dimension_count = std::get<0>(intervals[0]).size();

        const bool uniform_size = std::all_of(intervals.begin(), intervals.end(), [dimension_count](const auto& interval) {
            return std::get<0>(interval).size() == dimension_count && std::get<1>(interval).size() == dimension_count;
        });

        // are all sizes of the same shape?
        if (!uniform_size)
            throw std::runtime_error("inconsistent dimensionality of the intervals");

        // vectors to store the maximum start and minimum end for each dimension
        std::vector<T> max_start(dimension_count, std::numeric_limits<T>::min());
        std::vector<T> min_end(dimension_count, std::numeric_limits<T>::max());

        // update intervals
        std::for_each(intervals.begin(), intervals.end(), [&](const auto& interval) {
            const std::vector<T>& start = std::get<0>(interval);
            const std::vector<T>& end = std::get<1>(interval);

            std::transform(max_start.begin(), max_start.end(), start.begin(), max_start.begin(), std::max<T>);
            std::transform(min_end.begin(), min_end.end(), end.begin(), min_end.begin(), std::min<T>);
        });

        // does any dimension have invalid overlap?
        const bool invalid_overlap = std::any_of(max_start.begin(), max_start.end(), [&](T start_value) {
            size_t index = &start_value - &max_start[0];
            return start_value > min_end[index];
        });

        if (invalid_overlap)
          throw std::runtime_error("invalid overlap");

        // Return the max start and min end as the overlapping period
        return {max_start, min_end};
    }

}

#endif
