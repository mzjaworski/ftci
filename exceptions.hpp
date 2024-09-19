#ifndef EXCEPTIONS_HPP
#define EXCEPTIONS_HPP

#include <stdexcept>

struct program_halted: public std::runtime_error {
    explicit program_halted(): std::runtime_error("HALT") {}
    ~program_halted() override = default;
};

struct inconsistent_state: public std::runtime_error {
    explicit inconsistent_state(const std::string& what): std::runtime_error(what) {}
    ~inconsistent_state() override = default;
};

#endif
