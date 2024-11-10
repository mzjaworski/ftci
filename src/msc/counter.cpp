#include "../../include/ftci/msc/counter.hpp"

mz::ftci::msc::counter::counter(std::size_t value) : value(value) {}

mz::ftci::msc::counter::counter(const counter& other): value(other.value) {}

mz::ftci::msc::counter& mz::ftci::msc::counter::operator=(const counter& other) {
    this->value = other.value;
    return *this;
}

mz::ftci::msc::counter& mz::ftci::msc::counter::operator++() {
    ++value;
    return *this;
}

mz::ftci::msc::counter mz::ftci::msc::counter::operator++(int) {
    return value++;
}

mz::ftci::msc::counter& mz::ftci::msc::counter::operator+=(const std::size_t increment) {
    value += increment;
    return *this;
}

mz::ftci::msc::counter::operator std::size_t() const {
    return value;
}
