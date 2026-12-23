CC      := arm-none-eabi-gcc
CFLAGS  := -mcpu=cortex-m3 -mthumb -O2 -std=c11 -ffreestanding -nostdlib \
           -Wall -Wextra -Werror -fno-common -ffunction-sections -fdata-sections
LDFLAGS := -T linker.ld -Wl,--gc-sections
SRCS    := startup.c mock_tcpc.c pd_protocol.c main.c
BUILD   := build
NORMAL  := $(BUILD)/pd_src.elf
FAULT_OVP := $(BUILD)/pd_src_ovp.elf
FAULT_I2C := $(BUILD)/pd_src_i2c.elf

.PHONY: all ovp i2c clean
all: $(NORMAL) $(FAULT_OVP) $(FAULT_I2C)

$(NORMAL): $(SRCS) mock_tcpc.h pd_protocol.h linker.ld
	@mkdir -p $(BUILD)
	$(CC) $(CFLAGS) $(LDFLAGS) -Wl,-Map=$(BUILD)/pd_src.map $(SRCS) -o $@

$(FAULT_OVP): $(SRCS) mock_tcpc.h pd_protocol.h linker.ld
	@mkdir -p $(BUILD)
	$(CC) $(CFLAGS) -DFAULT_OVP=1 $(LDFLAGS) -Wl,-Map=$(BUILD)/pd_src_ovp.map $(SRCS) -o $@

$(FAULT_I2C): $(SRCS) mock_tcpc.h pd_protocol.h linker.ld
	@mkdir -p $(BUILD)
	$(CC) $(CFLAGS) -DFAULT_TCPC_I2C=1 $(LDFLAGS) -Wl,-Map=$(BUILD)/pd_src_i2c.map $(SRCS) -o $@

clean:
	rm -rf $(BUILD)
