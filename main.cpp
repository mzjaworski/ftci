#include "virtual_machine.hpp"
#include <iostream>

int main() {
    virtual_machine vm;
    std::vector<uint8_t> bytecode = {
        1, 0, 10,        // MOV R0, 10
        1, 1, 20,        // MOV R1, 20
        2, 2, 0, 1,      // ADD R2, R0, R1 (R2 = R0 + R1)
        1, 3, 2,         // MOV R3, 2
        4, 0, 2, 3,      // MUL R0, R2, R3 (R0 = R2 * R3)
        5                // HALT
    };

    // Run the VM
    vm.execute(bytecode);

    // Print the registers after execution
    vm.printRegisters();

    return 0;
}