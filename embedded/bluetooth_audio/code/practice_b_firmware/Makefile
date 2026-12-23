CC      := arm-none-eabi-gcc
CFLAGS  := -mcpu=cortex-m3 -mthumb -O2 -std=c11 -ffreestanding -nostdlib \
           -Wall -Wextra -Werror -fno-common -ffunction-sections -fdata-sections
LDFLAGS := -T linker.ld -Wl,--gc-sections -Wl,-Map=build/node_fw.map
SRCS    := startup.c mock_ble.c node.c
BUILD   := build
NORMAL  := $(BUILD)/node_fw.elf
FAULT   := $(BUILD)/node_fw_fault.elf

.PHONY: all fault clean
all: $(NORMAL) $(FAULT)

$(NORMAL): $(SRCS) mock_ble.h linker.ld
	@mkdir -p $(BUILD)
	$(CC) $(CFLAGS) $(LDFLAGS) $(SRCS) -o $@

$(FAULT): $(SRCS) mock_ble.h linker.ld
	@mkdir -p $(BUILD)
	$(CC) $(CFLAGS) -DFAULT_SENSOR_I2C=1 -T linker.ld -Wl,--gc-sections \
		-Wl,-Map=build/node_fw_fault.map $(SRCS) -o $@

fault: $(FAULT)
clean:
	rm -rf $(BUILD)
