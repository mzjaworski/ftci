#ifndef EXCEPTIONS_HPP
#define EXCEPTIONS_HPP

#include <stdexcept>

struct halt_called: public std::runtime_error {
    explicit halt_called(): std::runtime_error("HALT") {}
    ~halt_called() override = default;
};

struct inconsistent_state: public std::runtime_error {
    explicit inconsistent_state(const std::string& what): std::runtime_error(what) {}
    ~inconsistent_state() override = default;
};

#endif
