# MPS2-AN385 (Cortex-M3) 裸机雷达采集固件
CC      := arm-none-eabi-gcc
CFLAGS  := -mcpu=cortex-m3 -mthumb -O2 -std=c11 -ffreestanding -nostdlib \
           -Wall -Wextra -Werror -fno-common -ffunction-sections -fdata-sections
LDFLAGS := -T linker.ld -Wl,--gc-sections -Wl,-Map=build/radar_fw.map
SRCS    := startup.c mock_radar.c radar_ecu.c
HDRS    := mock_radar.h linker.ld

BUILD   := build
NORMAL  := $(BUILD)/radar_fw.elf
FAULT   := $(BUILD)/radar_fw_fault.elf

.PHONY: all fault clean

all: $(NORMAL) $(FAULT)

$(NORMAL): $(SRCS) $(HDRS)
	@mkdir -p $(BUILD)
	$(CC) $(CFLAGS) $(LDFLAGS) $(SRCS) -o $@

$(FAULT): $(SRCS) $(HDRS)
	@mkdir -p $(BUILD)
	$(CC) $(CFLAGS) -DFAULT_RF_PLL=1 -T linker.ld -Wl,--gc-sections \
		-Wl,-Map=build/radar_fw_fault.map $(SRCS) -o $@

fault: $(FAULT)

clean:
	rm -rf $(BUILD)
