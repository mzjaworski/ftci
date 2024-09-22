#include "../../include/ftci/msc/counter.hpp"

mz::ftci::msc::counter::counter(size_t value) : value(value) {}

mz::ftci::msc::counter& mz::ftci::msc::counter::operator++() {
    ++value;
    return *this;
}

mz::ftci::msc::counter mz::ftci::msc::counter::operator++(int) {
    return value++;
}

mz::ftci::msc::counter& mz::ftci::msc::counter::operator+=(const size_t increment) {
    value += increment;
    return *this;
}

mz::ftci::msc::counter::operator size_t() const {
    return value;
}
