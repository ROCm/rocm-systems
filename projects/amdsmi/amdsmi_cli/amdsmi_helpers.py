#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

import grp
import json
import logging
import math
import multiprocessing
import os
import platform
import re
import sys
import time
import glob
import errno
import pwd
import stat
import warnings
from typing import List, Optional, Set, Tuple, TYPE_CHECKING, Union

from enum import Enum
from pathlib import Path
from functools import lru_cache

if TYPE_CHECKING:
    from amdsmi_logger import AMDSMILogger

# Import amdsmi library
from amdsmi_init import *
from BDF import BDF

import amdsmi_cli_exceptions

# Drivers whose absence the CLI explains: driver -> (device label, PCI vendor ID, PCI base
# classes). The CPU's HSMP interface is an ACPI device, not a PCI function.
DRIVER_DEVICES = {
    "amdgpu": ("GPU", 0x1002, (0x03, 0x12)),  # display, processing accelerator
    "hsmp_acpi": ("CPU", None, ()),
    "ionic": ("AI NIC", 0x1DD8, (0x02,)),  # network controller
    "bnxt_en": ("NIC", 0x14E4, (0x02,)),
}
HSMP_ACPI_DEVICES = Path("/sys/bus/acpi/devices")


def gpu_board_temp_types():
    """GPU board temperature sensors queried by get_gpu_board_temperatures().

    A function rather than a module-level constant: amdsmi_interface.AmdSmiTemperatureType is
    only guaranteed to have every GPUBOARD_* member by the time this is actually called, not
    necessarily at module import (several tests load this file against a minimal fake
    amdsmi_interface that does not define it, since they never touch board temps). Tests that
    check this list against AmdSmiTemperatureType's GPUBOARD_NODE_FIRST..GPUBOARD_LAST range
    call it directly instead of parsing source for an inline list.
    """
    return [
        amdsmi_interface.AmdSmiTemperatureType.GPUBOARD_NODE_RETIMER_X,
        amdsmi_interface.AmdSmiTemperatureType.GPUBOARD_NODE_OAM_X_IBC,
        amdsmi_interface.AmdSmiTemperatureType.GPUBOARD_NODE_OAM_X_IBC_2,
        amdsmi_interface.AmdSmiTemperatureType.GPUBOARD_NODE_OAM_X_VDD18_VR,
        amdsmi_interface.AmdSmiTemperatureType.GPUBOARD_NODE_OAM_X_04_HBM_B_VR,
        amdsmi_interface.AmdSmiTemperatureType.GPUBOARD_NODE_OAM_X_04_HBM_D_VR,
        amdsmi_interface.AmdSmiTemperatureType.GPUBOARD_NODE_IBC_1,
        amdsmi_interface.AmdSmiTemperatureType.GPUBOARD_NODE_IBC_2,
        amdsmi_interface.AmdSmiTemperatureType.GPUBOARD_NODE_IBC_3,
        amdsmi_interface.AmdSmiTemperatureType.GPUBOARD_NODE_VDD_18_POL,
        amdsmi_interface.AmdSmiTemperatureType.GPUBOARD_NODE_VDD_18_HBM_B_POL,
        amdsmi_interface.AmdSmiTemperatureType.GPUBOARD_NODE_VDD_18_HBM_D_POL,
        amdsmi_interface.AmdSmiTemperatureType.GPUBOARD_NODE_54V_FUSE,
        amdsmi_interface.AmdSmiTemperatureType.GPUBOARD_NODE_PCB_TEMP_SENSOR_0,
        amdsmi_interface.AmdSmiTemperatureType.GPUBOARD_NODE_PCB_TEMP_SENSOR_1,
        amdsmi_interface.AmdSmiTemperatureType.GPUBOARD_NODE_PCB_TEMP_SENSOR_2,
        amdsmi_interface.AmdSmiTemperatureType.GPUBOARD_NODE_PCB_TEMP_SENSOR_3,
        amdsmi_interface.AmdSmiTemperatureType.GPUBOARD_NODE_PCB_TEMP_SENSOR_4,
        amdsmi_interface.AmdSmiTemperatureType.GPUBOARD_NODE_PCB_TEMP_SENSOR_5,
        amdsmi_interface.AmdSmiTemperatureType.GPUBOARD_NODE_PCB_TEMP_SENSOR_6,
        amdsmi_interface.AmdSmiTemperatureType.GPUBOARD_NODE_PCB_TEMP_SENSOR_7,
        amdsmi_interface.AmdSmiTemperatureType.GPUBOARD_NODE_PCB_TEMP_SENSOR_8,
        amdsmi_interface.AmdSmiTemperatureType.GPUBOARD_NODE_PCB_TEMP_SENSOR_9,
        amdsmi_interface.AmdSmiTemperatureType.GPUBOARD_NODE_GPU_THERMAL_SENSOR_0,
        amdsmi_interface.AmdSmiTemperatureType.GPUBOARD_NODE_GPU_THERMAL_SENSOR_1,
        amdsmi_interface.AmdSmiTemperatureType.GPUBOARD_NODE_GPU_THERMAL_SENSOR_2,
        amdsmi_interface.AmdSmiTemperatureType.GPUBOARD_NODE_GPU_THERMAL_SENSOR_3,
        amdsmi_interface.AmdSmiTemperatureType.GPUBOARD_NODE_FPGA,
        amdsmi_interface.AmdSmiTemperatureType.GPUBOARD_VDDCR_VDD0,
        amdsmi_interface.AmdSmiTemperatureType.GPUBOARD_VDDCR_VDD1,
        amdsmi_interface.AmdSmiTemperatureType.GPUBOARD_VDDCR_VDD2,
        amdsmi_interface.AmdSmiTemperatureType.GPUBOARD_VDDCR_VDD3,
        amdsmi_interface.AmdSmiTemperatureType.GPUBOARD_VDDCR_SOC_A,
        amdsmi_interface.AmdSmiTemperatureType.GPUBOARD_VDDCR_SOC_C,
        amdsmi_interface.AmdSmiTemperatureType.GPUBOARD_VDDCR_SOCIO_A,
        amdsmi_interface.AmdSmiTemperatureType.GPUBOARD_VDDCR_SOCIO_C,
        amdsmi_interface.AmdSmiTemperatureType.GPUBOARD_VDD_085_HBM,
        amdsmi_interface.AmdSmiTemperatureType.GPUBOARD_VDDCR_11_HBM_B,
        amdsmi_interface.AmdSmiTemperatureType.GPUBOARD_VDDCR_11_HBM_D,
        amdsmi_interface.AmdSmiTemperatureType.GPUBOARD_VDD_USR,
        amdsmi_interface.AmdSmiTemperatureType.GPUBOARD_VDDIO_11_E32,
        amdsmi_interface.AmdSmiTemperatureType.GPUBOARD_VDDIO_04_HBM_B,
        amdsmi_interface.AmdSmiTemperatureType.GPUBOARD_VDDIO_04_HBM_D,
        amdsmi_interface.AmdSmiTemperatureType.GPUBOARD_VDDCR_075_HBM_B,
        amdsmi_interface.AmdSmiTemperatureType.GPUBOARD_VDDCR_075_HBM_D,
        amdsmi_interface.AmdSmiTemperatureType.GPUBOARD_VDDIO_11_GTA_A,
        amdsmi_interface.AmdSmiTemperatureType.GPUBOARD_VDDIO_11_GTA_C,
        amdsmi_interface.AmdSmiTemperatureType.GPUBOARD_VDDAN_075_GTA_A,
        amdsmi_interface.AmdSmiTemperatureType.GPUBOARD_VDDAN_075_GTA_C,
        amdsmi_interface.AmdSmiTemperatureType.GPUBOARD_VDDCR_075_UCIE,
        amdsmi_interface.AmdSmiTemperatureType.GPUBOARD_VDDIO_065_UCIEAA,
        amdsmi_interface.AmdSmiTemperatureType.GPUBOARD_VDDIO_065_UCIEAM_A,
        amdsmi_interface.AmdSmiTemperatureType.GPUBOARD_VDDIO_065_UCIEAM_C,
        amdsmi_interface.AmdSmiTemperatureType.GPUBOARD_VDDAN_075,
        amdsmi_interface.AmdSmiTemperatureType.GPUBOARD_VDDCR_X0,
        amdsmi_interface.AmdSmiTemperatureType.GPUBOARD_VDDCR_X1,
        amdsmi_interface.AmdSmiTemperatureType.GPUBOARD_VDDIO_HBM_B,
        amdsmi_interface.AmdSmiTemperatureType.GPUBOARD_VDDIO_HBM_D,
        amdsmi_interface.AmdSmiTemperatureType.GPUBOARD_VDDCR_HBM_B,
        amdsmi_interface.AmdSmiTemperatureType.GPUBOARD_VDDCR_HBM_D,
    ]


def base_board_temp_types():
    """Baseboard temperature sensors queried by get_base_board_temperatures().

    See gpu_board_temp_types() above for why this is a function rather than a constant.
    """
    return [
        amdsmi_interface.AmdSmiTemperatureType.BASEBOARD_UBB_FPGA,
        amdsmi_interface.AmdSmiTemperatureType.BASEBOARD_UBB_FRONT,
        amdsmi_interface.AmdSmiTemperatureType.BASEBOARD_UBB_BACK,
        amdsmi_interface.AmdSmiTemperatureType.BASEBOARD_UBB_OAM7,
        amdsmi_interface.AmdSmiTemperatureType.BASEBOARD_UBB_IBC,
        amdsmi_interface.AmdSmiTemperatureType.BASEBOARD_UBB_UFPGA,
        amdsmi_interface.AmdSmiTemperatureType.BASEBOARD_UBB_OAM1,
        amdsmi_interface.AmdSmiTemperatureType.BASEBOARD_OAM_0_1_HSC,
        amdsmi_interface.AmdSmiTemperatureType.BASEBOARD_OAM_2_3_HSC,
        amdsmi_interface.AmdSmiTemperatureType.BASEBOARD_OAM_4_5_HSC,
        amdsmi_interface.AmdSmiTemperatureType.BASEBOARD_OAM_6_7_HSC,
        amdsmi_interface.AmdSmiTemperatureType.BASEBOARD_UBB_FPGA_0V72_VR,
        amdsmi_interface.AmdSmiTemperatureType.BASEBOARD_UBB_FPGA_3V3_VR,
        amdsmi_interface.AmdSmiTemperatureType.BASEBOARD_RETIMER_0_1_2_3_1V2_VR,
        amdsmi_interface.AmdSmiTemperatureType.BASEBOARD_RETIMER_4_5_6_7_1V2_VR,
        amdsmi_interface.AmdSmiTemperatureType.BASEBOARD_RETIMER_0_1_0V9_VR,
        amdsmi_interface.AmdSmiTemperatureType.BASEBOARD_RETIMER_4_5_0V9_VR,
        amdsmi_interface.AmdSmiTemperatureType.BASEBOARD_RETIMER_2_3_0V9_VR,
        amdsmi_interface.AmdSmiTemperatureType.BASEBOARD_RETIMER_6_7_0V9_VR,
        amdsmi_interface.AmdSmiTemperatureType.BASEBOARD_OAM_0_1_2_3_3V3_VR,
        amdsmi_interface.AmdSmiTemperatureType.BASEBOARD_OAM_4_5_6_7_3V3_VR,
        amdsmi_interface.AmdSmiTemperatureType.BASEBOARD_IBC_HSC,
        amdsmi_interface.AmdSmiTemperatureType.BASEBOARD_IBC,
        amdsmi_interface.AmdSmiTemperatureType.BASEBOARD_AMC_THERMAL_FPGA_DX,
        amdsmi_interface.AmdSmiTemperatureType.BASEBOARD_AMC_THERMAL_SENSOR_1,
        amdsmi_interface.AmdSmiTemperatureType.BASEBOARD_AMC_THERMAL_SENSOR_2,
        amdsmi_interface.AmdSmiTemperatureType.BASEBOARD_AMC_THERMAL_SENSOR_3,
        amdsmi_interface.AmdSmiTemperatureType.BASEBOARD_AMC_THERMAL_SENSOR_4,
    ]


class AMDSMIHelpers:
    """Helper functions that aren't apart of the AMDSMI API
    Useful for determining platform and device identifiers

    Functions:
        os_info: tuple ()
    """

    def __init__(self) -> None:
        self.operating_system = platform.system()

        self._is_hypervisor = False
        self._is_virtual_os = False
        self._is_baremetal = False
        self._is_passthrough = False

        self._is_linux = False
        self._is_windows = False

        # Counts and Tracking variables
        self._count_of_sets_called = 0
        self._previous_set_success_check = (
            amdsmi_interface.amdsmi_wrapper.AMDSMI_STATUS_UNKNOWN_ERROR
        )

        # Per-device failure aggregator for the record-then-finalize exit-code
        # model. See amdsmi_cli_exceptions.AmdSmiErrorCollector.
        self.error_collector = amdsmi_cli_exceptions.AmdSmiErrorCollector()

        # Check if the system is a virtual OS
        if self.operating_system.startswith("Linux"):
            self._is_linux = True
            logging.debug(f"AMDSMIHelpers: Platform is linux:{self._is_linux}")

            try:
                with open("/proc/cpuinfo", "r") as f:
                    if "hypervisor" in f.read():
                        self._is_virtual_os = True
            except IOError:
                pass

            self._is_baremetal = not self._is_virtual_os

        if self._is_virtual_os:
            # If hard coded passthrough device ids exist on Virtual OS,
            #   then it is a passthrough system
            output = self.get_pci_device_ids()
            passthrough_device_ids = ["7460", "73c8", "74a0", "74a1", "74a2"]
            if any(("0x" + device_id) in output for device_id in passthrough_device_ids):
                self._is_baremetal = True
                self._is_virtual_os = False
                self._is_passthrough = True

            # Check for passthrough system dynamically via drm querying id_flags
            try:
                if self.is_amdgpu_initialized() and not self._is_passthrough:
                    device_handles = amdsmi_interface.amdsmi_get_processor_handles()
                    for dev in device_handles:
                        virtualization_info = amdsmi_interface.amdsmi_get_gpu_virtualization_mode(
                            dev
                        )
                        if (
                            virtualization_info["mode"]
                            == amdsmi_interface.AmdSmiVirtualizationMode.PASSTHROUGH
                        ):
                            self._is_baremetal = True
                            self._is_virtual_os = False
                            self._is_passthrough = True
                            break  # Once passthrough is determined, we can immediately break
            except amdsmi_exception.AmdSmiLibraryException as e:
                logging.debug(
                    "Unable to determine virtualization status: " + str(e.get_error_code())
                )

        self.convert_clock_type = {
            "sys": amdsmi_interface.AmdSmiClkType.SYS,
            "mem": amdsmi_interface.AmdSmiClkType.MEM,
            "df": amdsmi_interface.AmdSmiClkType.DF,
            "fclk": amdsmi_interface.AmdSmiClkType.DF,
            "soc": amdsmi_interface.AmdSmiClkType.SOC,
            "dcef": amdsmi_interface.AmdSmiClkType.DCEF,
            # vclk and dclk currently do not support levels so average clk is given for frequency levels
            "vclk0": amdsmi_interface.AmdSmiClkType.VCLK0,
            "vclk1": amdsmi_interface.AmdSmiClkType.VCLK1,
            "dclk0": amdsmi_interface.AmdSmiClkType.DCLK0,
            "dclk1": amdsmi_interface.AmdSmiClkType.DCLK1,
        }

    def increment_set_count(self):
        self._count_of_sets_called += 1

    def get_set_count(self):
        return self._count_of_sets_called

    def assign_previous_set_success_check(self, status):
        """Assigns the previous set success check to the status provided.
        This is used to determine if the last set was successful or not.
        """
        self._previous_set_success_check = status

    def get_previous_set_success_check(self):
        """Returns the previous set success check.
        This is used to determine if the last set was successful or not.
        """
        return self._previous_set_success_check

    def is_virtual_os(self):
        return self._is_virtual_os

    def is_hypervisor(self):
        # Returns True if hypervisor is enabled on the system
        return self._is_hypervisor

    def is_baremetal(self):
        # Returns True if system is baremetal, if system is hypervisor this should return False
        return self._is_baremetal

    def is_passthrough(self):
        return self._is_passthrough

    def is_linux(self):
        return self._is_linux

    def is_windows(self):
        return self._is_windows

    def os_info(self, string_format=True):
        """Return operating_system and type information ex. (Linux, Baremetal)
        params:
            string_format (bool) True to return in string format, False to return Tuple
        returns:
            str or (str, str)
        """
        operating_system = ""
        if self.is_linux():
            operating_system = "Linux"
        elif self.is_windows():
            operating_system = "Windows"
        else:
            operating_system = "Unknown"

        operating_system_type = ""
        if self.is_baremetal():
            operating_system_type = "Baremetal"
        elif self.is_virtual_os():
            operating_system_type = "Guest"
        elif self.is_hypervisor():
            operating_system_type = "Hypervisor"
        else:
            operating_system_type = "Unknown"

        # Passthrough Override
        if self.is_passthrough():
            operating_system_type = "Guest (Passthrough)"

        if string_format:
            return f"{operating_system} {operating_system_type}"

        return (operating_system, operating_system_type)

    def get_amdsmi_init_flag(self):
        return AMDSMI_INIT_FLAG

    def is_amdgpu_initialized(self):
        return AMDSMI_INIT_FLAG & amdsmi_interface.amdsmi_wrapper.AMDSMI_INIT_AMD_GPUS

    def is_amd_hsmp_initialized(self):
        return AMDSMI_INIT_FLAG & amdsmi_interface.amdsmi_wrapper.AMDSMI_INIT_AMD_CPUS

    def is_ainic_initialized(self):
        return AMDSMI_INIT_FLAG & amdsmi_interface.amdsmi_wrapper.AMDSMI_INIT_AMD_NICS

    def is_driver_loaded(self, driver):
        """Returns True if *driver* (a DRIVER_DEVICES key) is loaded, even if the CLI did
        not initialize it (e.g. CPU init turned off with AMDSMI_DISABLE_CPU_INIT)."""
        if driver == "amdgpu":
            return bool(self.is_amdgpu_initialized()) or self._is_module_live("amdgpu")
        if driver == "hsmp_acpi":
            # Either CPU driver (hsmp_acpi or amd_hsmp) creates /dev/hsmp
            return bool(self.is_amd_hsmp_initialized()) or os.path.exists("/dev/hsmp")
        return self._is_module_live(driver)

    @staticmethod
    def _is_module_live(module):
        try:
            return (Path("/sys/module") / module / "initstate").read_text().strip() == "live"
        except OSError:
            return False

    def get_devices_without_driver(self, driver):
        """Returns the devices present for *driver* while it is not loaded.

        PCI addresses for GPUs and NICs, ACPI device names for the CPU; empty when the
        driver is loaded or none of its hardware is present.
        """
        cache = self.__dict__.setdefault("_devices_without_driver", {})
        if driver not in cache:
            if self.is_driver_loaded(driver):
                devices = []
            elif driver == "hsmp_acpi":
                devices = sorted(path.name for path in HSMP_ACPI_DEVICES.glob("AMDI0097:*"))
            else:
                _, vendor_id, base_classes = DRIVER_DEVICES[driver]
                devices = self.get_pci_devices_without_driver(vendor_id, base_classes, driver)
            cache[driver] = devices
        return cache[driver]

    def get_missing_drivers(self):
        """Returns the drivers that are not loaded although their hardware is present."""
        return [driver for driver in DRIVER_DEVICES if self.get_devices_without_driver(driver)]

    def get_driver_notes(self, args):
        """Returns a note for each missing driver of the command in *args*.

        Only drivers for the device types the user selected (-g, -U/-O, -N) count, if any.
        """
        selected = set()
        for option, drivers in (
            ("gpu", ("amdgpu",)),
            ("cpu", ("hsmp_acpi",)),
            ("core", ("hsmp_acpi",)),
            ("nic", ("ionic", "bnxt_en")),
        ):
            if getattr(args, option, None) is not None:
                selected.update(drivers)
        notes = []
        for driver in getattr(args, "note_drivers", ()):
            devices = self.get_devices_without_driver(driver)
            if devices and (not selected or driver in selected):
                label = DRIVER_DEVICES[driver][0]
                notes.append(
                    f"Note: {label} {' '.join(devices)}: {driver} driver not loaded"
                    f" (sudo modprobe {driver})"
                )
        return notes

    def get_handles_by_processor_type(self, processor_type):
        """Get all processor handles of a given type across all sockets."""
        handles = []
        for socket in amdsmi_interface.amdsmi_get_socket_handles():
            result = amdsmi_interface.amdsmi_get_processor_handles_by_type(socket, processor_type)
            handles.extend(result["processor_handles"])
        return handles

    def get_gpu_handles(self):
        return self.get_handles_by_processor_type(amdsmi_interface.AmdSmiProcessorType.AMD_GPU)

    def get_ainic_handles(self):
        return self.get_handles_by_processor_type(amdsmi_interface.AmdSmiProcessorType.AMD_AINIC)

    def get_rocm_version(self):
        try:
            rocm_lib_status, rocm_version = amdsmi_interface.amdsmi_get_rocm_version()
            if rocm_lib_status is not True:
                return "N/A"
            return rocm_version
        except amdsmi_interface.AmdSmiLibraryException as e:
            return "N/A"

    def get_cpu_choices(self):
        """Return dictionary of possible CPU choices and string of the output:
            Dictionary will be in format: cpus[ID]: Device Handle)
            String output will be in format:
                "ID: 0 "
        params:
            None
        return:
            (dict, str) : (cpu_choices, cpu_choices_str)
        """
        cpu_choices = {}
        cpu_choices_str = ""

        cpu_handles = []
        try:
            # amdsmi_get_cpu_handles() returns the cpu socket handles stored for cpu_id
            ret = amdsmi_interface.amdsmi_get_cpu_handles()
            cpu_handles = ret["processor_handles"]
        except amdsmi_interface.AmdSmiLibraryException as e:
            if e.err_code in (
                amdsmi_interface.amdsmi_wrapper.AMDSMI_STATUS_NOT_INIT,
                amdsmi_interface.amdsmi_wrapper.AMDSMI_STATUS_DRIVER_NOT_LOADED,
            ):
                logging.info(
                    "Unable to get device choices, driver not initialized (amd_hsmp  or hsmp_acpi not found in modules)"
                )
            else:
                raise e
        if len(cpu_handles) == 0:
            logging.info(
                "Unable to find any devices, check if driver is initialized (amd_hsmp or hsmp_acpi not found in modules)"
            )
        else:
            # Handle spacing for the gpu_choices_str
            max_padding = int(math.log10(len(cpu_handles))) + 1

            for cpu_id, device_handle in enumerate(cpu_handles):
                cpu_choices[str(cpu_id)] = {"Device Handle": device_handle}
                if cpu_id == 0:
                    id_padding = max_padding
                else:
                    id_padding = max_padding - int(math.log10(cpu_id))
                cpu_choices_str += f"ID: {cpu_id}\n"

            # Add the all option to the gpu_choices
            cpu_choices["all"] = "all"
            cpu_choices_str += f"  all{' ' * max_padding}| Selects all devices\n"

        return (cpu_choices, cpu_choices_str)

    def get_core_choices(self):
        """Return dictionary of possible Core choices and string of the output:
            Dictionary will be in format: coress[ID]: Device Handle)
            String output will be in format:
                "ID: 0 "
        params:
            None
        return:
            (dict, str) : (core_choices, core_choices_str)
        """
        core_choices = {}
        core_choices_str = ""

        core_handles = []
        try:
            # amdsmi_get_cpucore_handles() returns the core handles stored for core_id
            core_handles = amdsmi_interface.amdsmi_get_cpucore_handles()
        except amdsmi_interface.AmdSmiLibraryException as e:
            if e.err_code in (
                amdsmi_interface.amdsmi_wrapper.AMDSMI_STATUS_NOT_INIT,
                amdsmi_interface.amdsmi_wrapper.AMDSMI_STATUS_DRIVER_NOT_LOADED,
            ):
                logging.info(
                    "Unable to get device choices, driver not initialized (amd_hsmp  or hsmp_acpi not found in modules)"
                )
            else:
                raise e
        if len(core_handles) == 0:
            logging.info(
                "Unable to find any devices, check if driver is initialized (amd_hsmp or hsmp_acpi  not found in modules)"
            )
        else:
            # Handle spacing for the gpu_choices_str
            max_padding = int(math.log10(len(core_handles))) + 1

            for core_id, device_handle in enumerate(core_handles):
                core_choices[str(core_id)] = {"Device Handle": device_handle}
                if core_id == 0:
                    id_padding = max_padding
                else:
                    id_padding = max_padding - int(math.log10(core_id))
            core_choices_str += f"ID: 0 - {len(core_handles) - 1}\n"

            # Add the all option to the core_choices
            core_choices["all"] = "all"
            core_choices_str += f"  all{' ' * max_padding}| Selects all devices\n"

        return (core_choices, core_choices_str)

    def get_output_format(self):
        """Returns the output format read from sys.argv
        Returns:
            str: outputformat
        """
        args = sys.argv[1:]
        outputformat = "human"
        if "--json" in args or "--j" in args:
            outputformat = "json"
        elif "--csv" in args or "--c" in args:
            outputformat = "csv"
        return outputformat

    @staticmethod
    def _query_or_na(query, device_handle):
        """Run a device query, returning "N/A" if the library reports an error."""
        try:
            return query(device_handle)
        except amdsmi_exception.AmdSmiLibraryException:
            return "N/A"

    def get_gpu_driver_info(self, device_handle) -> dict:
        """Driver info with the full version and the driver package.

        An older library or amdsmi package only has amdsmi_get_gpu_driver_info(); its module
        version then stands in for the full version and no package is reported.
        """
        get_driver_info_v2 = getattr(amdsmi_interface, "amdsmi_get_gpu_driver_info_v2", None)
        if get_driver_info_v2 is None:
            logging.debug("The amdsmi package has no amdsmi_get_gpu_driver_info_v2()")
        else:
            try:
                return get_driver_info_v2(device_handle)
            except amdsmi_exception.AmdSmiLibraryException as error:
                if (
                    error.get_error_code()
                    != amdsmi_interface.amdsmi_wrapper.AMDSMI_STATUS_NOT_SUPPORTED
                ):
                    raise
                logging.debug("amdsmi_get_gpu_driver_info_v2() is not supported, trying v1")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            info = amdsmi_interface.amdsmi_get_gpu_driver_info(device_handle)
        return {
            **info,
            "driver_kernel_version": "N/A",
            "amdgpu_driver_version": "N/A",
            "driver_build_version": "N/A",
            "driver_full_version": info["driver_version"],
            "driver_package": "N/A",
        }

    def get_gpu_cuid_info(self, device_handle):
        """CUID presentation metadata."""
        result = {
            "cuid": "N/A",
            "component_type": "UNKNOWN",
            "source": "UNKNOWN",
            "temporary": "unknown",
            "cuid_metadata_status": "unknown",
        }
        try:
            info = amdsmi_interface.amdsmi_get_gpu_cuid_info(device_handle)
        except (amdsmi_exception.AmdSmiLibraryException, AttributeError) as error:
            if not isinstance(error, amdsmi_exception.AmdSmiLibraryException):
                result["cuid_metadata_status"] = "unsupported"
            elif (
                error.get_error_code()
                == amdsmi_interface.amdsmi_wrapper.AMDSMI_STATUS_NOT_SUPPORTED
            ):
                result.update(
                    component_type="N/A",
                    source="N/A",
                    temporary="N/A",
                    cuid_metadata_status="not_supported",
                )
            else:
                result["cuid_metadata_status"] = f"amdsmi_error_{error.get_error_code()}"
            # Older libraries may provide the CUID-only API but not its metadata.
            try:
                cuid = amdsmi_interface.amdsmi_get_gpu_device_cuid(device_handle)
            except (amdsmi_exception.AmdSmiLibraryException, AttributeError):
                return result
            if cuid and cuid != "N/A":
                result["cuid"] = cuid
            return result

        cuid = info.get("derived")
        if not cuid or cuid == "N/A":
            result["cuid_metadata_status"] = "invalid_value"
            return result
        result.update(cuid=cuid, cuid_metadata_status="available")
        result["component_type"] = info.get("component_type", "UNKNOWN")
        source = info.get("source")
        if source in ("DRIVER", "LIBRARY", "UNKNOWN"):
            result["source"] = source
        else:
            result["cuid_metadata_status"] = "partial"
        temporary = info.get("auxiliary")
        if isinstance(temporary, bool):
            result["temporary"] = temporary
        else:
            result["cuid_metadata_status"] = "partial"
        return result

    def get_gpu_choices(self):
        """Return dictionary of possible GPU choices and string of the output:
            Dictionary will be in format: gpus[ID] : (BDF, UUID, Device Handle)
            String output will be in format:
                "ID: 0 | BDF: 0000:23:00.0 | UUID: ffffffff-0000-1000-0000-000000000000"
        params:
            None
        return:
            (dict, str) : (gpu_choices, gpu_choices_str)
        """
        gpu_choices = {}
        gpu_choices_str = ""
        device_handles = []

        try:
            # amdsmi_get_processor_handles returns the device_handles sorted for gpu_id
            device_handles = amdsmi_interface.amdsmi_get_processor_handles()
        except amdsmi_interface.AmdSmiLibraryException as e:
            if e.err_code in (
                amdsmi_interface.amdsmi_wrapper.AMDSMI_STATUS_NOT_INIT,
                amdsmi_interface.amdsmi_wrapper.AMDSMI_STATUS_DRIVER_NOT_LOADED,
            ):
                logging.info(
                    "Unable to get device choices, driver not initialized (amdgpu not found in modules)"
                )
            else:
                raise e

        if len(device_handles) == 0:
            logging.info(
                "Unable to find any devices, check if driver is initialized (amdgpu not found in modules)"
            )
        else:
            # Handle spacing for the gpu_choices_str
            max_padding = int(math.log10(len(device_handles))) + 1

            for gpu_id, device_handle in enumerate(device_handles):
                bdf = self._query_or_na(amdsmi_interface.amdsmi_get_gpu_device_bdf, device_handle)
                uuid = self._query_or_na(amdsmi_interface.amdsmi_get_gpu_device_uuid, device_handle)
                cuid = self._query_or_na(amdsmi_interface.amdsmi_get_gpu_device_cuid, device_handle)
                gpu_choices[str(gpu_id)] = {
                    "bdf": bdf,
                    "UUID": uuid,
                    "CUID": cuid,
                    "Device Handle": device_handle,
                }

                if gpu_id == 0:
                    id_padding = max_padding
                else:
                    id_padding = max_padding - int(math.log10(gpu_id))
                gpu_choices_str += (
                    f"ID: {gpu_id}{' ' * id_padding}| BDF: {bdf} | UUID: {uuid} | CUID: {cuid}\n"
                )

            # Add the all option to the gpu_choices
            gpu_choices["all"] = "all"
            gpu_choices_str += f"  all{' ' * max_padding}| Selects all devices\n"

        return (gpu_choices, gpu_choices_str)

    def nic_choices_from_nic_info(
        self, nic_info, nic_id, device_handle, max_padding, nic_choices, nic_choices_str
    ):
        bdf = nic_info["bdf"]
        uuid = nic_info["UUID"]

        nic_choices[str(nic_id)] = {"bdf": bdf, "UUID": uuid, "Device Handle": device_handle}

        if nic_id == 0:
            id_padding = max_padding
        else:
            id_padding = max_padding - int(math.log10(nic_id))
        nic_choices_str += f"ID: {nic_id}{' ' * id_padding}| BDF: {bdf} | UUID: {uuid}\n"
        return nic_choices, nic_choices_str

    def get_nic_choices(self):
        nic_choices = {}
        nic_choices_str = ""
        ainic_device_handles = []

        try:
            ainic_device_handles = self.get_ainic_handles()

        except amdsmi_interface.AmdSmiLibraryException as e:
            if e.err_code in (
                amdsmi_interface.amdsmi_wrapper.AMDSMI_STATUS_NOT_INIT,
                amdsmi_interface.amdsmi_wrapper.AMDSMI_STATUS_DRIVER_NOT_LOADED,
            ):
                logging.info(
                    "Unable to get device choices, driver not initialized (IONIC_NIC, RDMA_NIC not found in modules)"
                )
            else:
                raise e

        if len(ainic_device_handles) == 0:
            logging.info(
                "Unable to find any devices, check if driver is initialized (IONIC_NIC, RDMA_NIC not found in modules)"
            )
        else:
            # Handle spacing for the gpu_choices_str
            max_padding = int(math.log10(len(ainic_device_handles))) + 1

            for nic_id, device_handle in enumerate(ainic_device_handles):
                try:
                    nic_info = amdsmi_interface.amdsmi_get_ainic_info(device_handle)
                except amdsmi_interface.AmdSmiLibraryException as e:
                    # One failing NIC must not stop the parser, and every subcommand builds it.
                    logging.debug(f"Unable to read NIC {nic_id} identity: {e}")
                    nic_info = {"bdf": "N/A", "UUID": "N/A"}
                nic_choices, nic_choices_str = self.nic_choices_from_nic_info(
                    nic_info, nic_id, device_handle, max_padding, nic_choices, nic_choices_str
                )

            # Add the all option to the gpu_choices
            nic_choices["all"] = "all"
            nic_choices_str += f"  all{' ' * max_padding}| Selects all devices\n"

        return (nic_choices, nic_choices_str)

    @staticmethod
    def is_valid_ampp_field_name(name) -> bool:
        """Check a candidate AMPP field name against the same constraints
        amdsmi_configure_ampp_profile()/the driver enforce: a non-empty str
        whose UTF-8 encoding fits in AMDSMI_MAX_STRING_LENGTH bytes.

        Shared between the CLI's --ampp-configure argv parsing
        (amdsmi_parser.py) and its @<file> JSON restore path
        (set_value.py) so the two entry points can't drift apart.
        """
        if not isinstance(name, str) or not name:
            return False
        try:
            # A str may contain a lone UTF-16 surrogate (e.g. via
            # surrogateescape on argv, or from JSON), which is a valid
            # Unicode code point but not valid UTF-8.
            return len(name.encode("utf-8")) < amdsmi_interface.AMDSMI_MAX_STRING_LENGTH
        except UnicodeEncodeError:
            return False

    # Shared int64 range, reused by parse_ampp_field_value and
    # parse_power_stabilization_token so the two sets of literals can't drift.
    _INT64_MIN = -(2**63)
    _INT64_MAX_EXCLUSIVE = 2**63

    @classmethod
    def _fits_int64(cls, value: int) -> bool:
        """Range check for anything that lands in an int64 ctypes field
        (Power Stabilization's int64_t value / AMPP field values)."""
        return cls._INT64_MIN <= value < cls._INT64_MAX_EXCLUSIVE

    @staticmethod
    def parse_ampp_field_value(value) -> Optional[int]:
        """Parse and range-check a candidate AMPP field value the same way
        amdsmi_configure_ampp_profile() will (it assigns straight into an
        int64 ctypes struct field). Returns the parsed int, or None if
        `value` isn't representable as an int64 -- int(value) itself raises
        TypeError/ValueError/OverflowError for a non-numeric or
        out-of-range value (e.g. bare JSON Infinity/NaN)."""
        try:
            parsed = int(value)
        except (TypeError, ValueError, OverflowError):
            return None
        if not AMDSMIHelpers._fits_int64(parsed):
            return None
        return parsed

    @staticmethod
    def _sanitize_for_error_message(raw_value, max_len=64) -> str:
        """Strip non-printable characters and cap the length of file-controlled
        text before embedding it in a raised error message, so a malicious
        `@<path>` replay file can't forge terminal output (e.g. ANSI escapes)
        via a parse-failure message."""
        sanitized = re.sub(r"[^\x20-\x7e]", "?", str(raw_value))
        if len(sanitized) > max_len:
            sanitized = sanitized[:max_len] + "..."
        return sanitized

    @staticmethod
    def parse_power_stabilization_token(
        token: str, ignore_read_only: bool
    ) -> Optional[Tuple["amdsmi_interface.AmdSmiPowerStabilizationParamId", int]]:
        """Parse a single 'KEY=VALUE' Power Stabilization token into
        (AmdSmiPowerStabilizationParamId, value).

        Shared between --power-stabilization-configure's direct KEY=VALUE
        argv parsing (amdsmi_parser.py) and its @<file> JSON restore path
        (set_value.py) so the two entry points can't drift apart.

        Returns None for "host_control=..." when ignore_read_only is True
        (HOST_CONTROL isn't a settable param_id at all, so it's silently
        skipped when replaying a full `static --json` dump). Raises
        ValueError with a user-facing message for any other malformed
        token, unknown key, or unparsable value.
        """
        param_ids = amdsmi_interface.AmdSmiPowerStabilizationParamId
        allowed_keys = {name.lower(): member for name, member in param_ids.__members__.items()}

        if "=" not in token:
            raise ValueError(
                f"Invalid KEY=VALUE pair '{AMDSMIHelpers._sanitize_for_error_message(token)}'"
            )
        key, _, raw_value = token.partition("=")
        key = key.strip().lower()
        raw_value = raw_value.strip()
        safe_key = AMDSMIHelpers._sanitize_for_error_message(key)
        safe_value = AMDSMIHelpers._sanitize_for_error_message(raw_value)

        if key == "host_control":
            if ignore_read_only:
                return None
            raise ValueError("HOST_CONTROL is read-only and cannot be set")

        if key not in allowed_keys:
            raise ValueError(
                f"Invalid Power Stabilization key '{safe_key}'. Valid keys are: "
                + ", ".join(sorted(allowed_keys))
            )

        param_id = allowed_keys[key]
        if param_id == param_ids.INSERTION_PRIORITY and not raw_value.lstrip("-").isdigit():
            try:
                value = int(amdsmi_interface.AmdSmiHawkInsertionPriority[raw_value.upper()])
            except KeyError:
                raise ValueError(
                    f"Invalid value '{safe_value}' for insertion_priority. Valid values are: "
                    + ", ".join(amdsmi_interface.AmdSmiHawkInsertionPriority.__members__)
                ) from None
        elif param_id in (param_ids.ENABLE, param_ids.RAMP_ENABLE):
            bool_map = {"on": 1, "true": 1, "1": 1, "off": 0, "false": 0, "0": 0}
            value = bool_map.get(raw_value.lower())
            if value is None:
                raise ValueError(
                    f"Invalid value '{safe_value}' for {key}. Valid values are: "
                    "on, off, true, false, 1, 0"
                )
        else:
            try:
                value = int(raw_value)
            except ValueError:
                raise ValueError(
                    f"Invalid value '{safe_value}' for {key}: must be an integer"
                ) from None
            # ctypes silently truncates an out-of-int64-range value when it's
            # passed as the int64_t parameter; reject it here instead of
            # letting the CLI report "success" for a value that was never
            # actually written.
            if not AMDSMIHelpers._fits_int64(value):
                raise ValueError(
                    f"Invalid value '{safe_value}' for {key}: must fit in a signed 64-bit integer"
                )

        return (param_id, value)

    @staticmethod
    def is_UUID(uuid_question: str) -> bool:
        """Determine if given string is of valid UUID format
        Args:
            uuid_question (str): the given string to be evaluated.
        Returns:
            True or False: whether the UUID given matches the UUID format.
        """
        UUID_pattern = re.compile(
            "^[a-f0-9]{8}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{12}$", flags=re.IGNORECASE
        )
        if re.match(UUID_pattern, uuid_question) is None:
            return False
        return True

    def get_device_handles_from_gpu_selections(
        self, gpu_selections: List[str], gpu_choices=None
    ) -> tuple:
        """Convert provided gpu_selections to device_handles

        Args:
            gpu_selections (list[str]): Selected GPU ID(s), BDF(s), or UUID(s):
                    ex: ID:0  | BDF:0000:23:00.0 | UUID:ffffffff-0000-1000-0000-000000000000
            gpu_choices (dict{gpu_choices}): This is a dictionary of the possible gpu_choices
        Returns:
            (True, True, list[device_handles]): Returns a list of all the gpu_selections converted to
                amdsmi device_handles
            (False, valid_gpu_format, str): Return False, whether the format of the GPU input is valid, and the first input that failed to be converted
        """
        if "all" in gpu_selections:
            return True, True, amdsmi_interface.amdsmi_get_processor_handles()

        if isinstance(gpu_selections, str):
            gpu_selections = [gpu_selections]

        if gpu_choices is None:
            # obtains dictionary of possible gpu choices
            gpu_choices = self.get_gpu_choices()[0]

        selected_device_handles = []
        for gpu_selection in gpu_selections:
            valid_gpu_choice = False

            for gpu_id, gpu_info in gpu_choices.items():
                bdf = gpu_info["bdf"]
                is_bdf = True
                uuid = gpu_info["UUID"]
                cuid = gpu_info["CUID"]
                device_handle = gpu_info["Device Handle"]

                # Check if passed gpu is a gpu ID or UUID
                if (
                    gpu_selection == gpu_id
                    or gpu_selection.lower() == uuid
                    or gpu_selection.lower() == cuid
                ):
                    selected_device_handles.append(device_handle)
                    valid_gpu_choice = True
                    break
                else:  # Check if gpu passed is a BDF object
                    try:
                        if BDF(gpu_selection) == BDF(bdf):
                            selected_device_handles.append(device_handle)
                            valid_gpu_choice = True
                            break
                    except Exception:
                        is_bdf = False
                        pass

            if not valid_gpu_choice:
                logging.debug(
                    f"AMDSMIHelpers.get_device_handles_from_gpu_selections - Unable to convert {gpu_selection}"
                )
                valid_gpu_format = True
                if not self.is_UUID(gpu_selection) and not gpu_selection.isdigit() and not is_bdf:
                    valid_gpu_format = False
                return False, valid_gpu_format, gpu_selection
        return True, True, selected_device_handles

    def get_device_handles_from_nic_selections(self, nic_selections: List[str], nic_choices=None):
        """Convert provided nic_selections to device_handles

        Args:
            nic_selections (list[str]): Selected NIC ID(s), BDF(s), or UUID(s):
                    ex: ID:0  | BDF:0000:23:00.0 | UUID:ffffffff-0000-1000-0000-000000000000
            nic_choices (dict{nic_choices}): This is a dictionary of the possible gpu_choices
        Returns:
            (True, list[device_handles]): Returns a list of all the nic_selections converted to
                amdsmi device_handles
            (False, str): Return False, and the first input that failed to be converted
        """
        if "all" in nic_selections:
            return (True, self.get_ainic_handles())

        if isinstance(nic_selections, str):
            nic_selections = [nic_selections]

        if nic_choices is None:
            nic_choices = self.get_nic_choices()[0]

        selected_device_handles = []
        for nic_selection in nic_selections:
            valid_nic_choice = False

            # ID and UUID are matched against every choice before the selection is read as a
            # BDF: BDF() raises for anything that is not one, which hid every ID but the first.
            for nic_id, nic_info in nic_choices.items():
                if nic_selection == nic_id or nic_selection.lower() == nic_info["UUID"]:
                    selected_device_handles.append(nic_info["Device Handle"])
                    valid_nic_choice = True
                    break

            if not valid_nic_choice:
                try:
                    selected_bdf = BDF(nic_selection)
                except BDF.BDFError:
                    logging.debug(
                        f"AMDSMIHelpers.get_device_handles_from_nic_selections - {nic_selection} is not a BDF"
                    )
                else:
                    for nic_info in nic_choices.values():
                        if nic_info["bdf"] != "N/A" and selected_bdf == BDF(nic_info["bdf"]):
                            selected_device_handles.append(nic_info["Device Handle"])
                            valid_nic_choice = True
                            break

            if not valid_nic_choice:
                logging.debug(
                    f"AMDSMIHelpers.get_device_handles_from_nic_selections - Unable to convert {nic_selection}"
                )

                return False, nic_selection

        return True, selected_device_handles

    def get_device_handles_from_cpu_selections(self, cpu_selections: List[str], cpu_choices=None):
        """Convert provided cpu_selections to device_handles

        Args:
            cpu_selections (list[str]): Selected CPU ID(s):
                    ex: ID:0
            cpu_choices (dict{cpu_choices}): This is a dictionary of the possible cpu_choices
        Returns:
            (True, list[device_handles]): Returns a list of all the cpu_selections converted to
                amdsmi device_handles
            (False, str): Return False, and the first input that failed to be converted
        """
        if "all" in cpu_selections:
            ret = amdsmi_interface.amdsmi_get_cpu_handles()
            cpus = ret["processor_handles"]
            return True, True, cpus

        if isinstance(cpu_selections, str):
            cpu_selections = [cpu_selections]

        if cpu_choices is None:
            cpu_choices = self.get_cpu_choices()[0]

        selected_device_handles = []
        for cpu_selection in cpu_selections:
            valid_cpu_choice = False
            for cpu_id, cpu_info in cpu_choices.items():
                device_handle = cpu_info["Device Handle"]

                # Check if passed gpu is a gpu ID
                if cpu_selection == cpu_id:
                    selected_device_handles.append(device_handle)
                    valid_cpu_choice = True
                    break
            if not valid_cpu_choice:
                logging.debug(
                    f"AMDSMIHelpers.get_device_handles_from_cpu_selections - Unable to convert {cpu_selection}"
                )
                valid_cpu_format = True
                if not cpu_selection.isdigit():
                    valid_cpu_format = False
                return False, valid_cpu_format, cpu_selection
        return True, True, selected_device_handles

    def get_device_handles_from_core_selections(
        self, core_selections: List[str], core_choices=None
    ):
        """Convert provided core_selections to device_handles

        Args:
            core_selections (list[str]): Selected CORE ID(s):
                    ex: ID:0
            core_choices (dict{core_choices}): This is a dictionary of the possible core_choices
        Returns:
            (True, list[device_handles]): Returns a list of all the core_selections converted to
                amdsmi device_handles
            (False, str): Return False, and the first input that failed to be converted
        """
        if "all" in core_selections:
            return True, True, amdsmi_interface.amdsmi_get_cpucore_handles()

        if isinstance(core_selections, str):
            core_selections = [core_selections]

        if core_choices is None:
            core_choices = self.get_core_choices()[0]

        selected_device_handles = []
        for core_selection in core_selections:
            valid_core_choice = False
            for core_id, core_info in core_choices.items():
                device_handle = core_info["Device Handle"]

                # Check if passed core is a core ID
                if core_selection == core_id:
                    selected_device_handles.append(device_handle)
                    valid_core_choice = True
                    break
            if not valid_core_choice:
                logging.debug(
                    f"AMDSMIHelpers.get_device_handles_from_core_selections - Unable to convert {core_selection}"
                )
                valid_core_format = True
                if not core_selection.isdigit():
                    valid_core_format = False
                return False, valid_core_format, core_selection
        return True, True, selected_device_handles

    def get_oam_0_device_handle(self):
        """Get the device handle associated with OAM ID 0.

        Args:
            None
        Returns:
            device_handle: The device handle for OAM ID 0
        Raises:
            AmdSmiLibraryException: If the operation fails or no matching handle is found
        """
        # Get device handle with OAM ID 0
        device_handles = amdsmi_interface.amdsmi_get_processor_handles()
        for device_handle in device_handles:
            try:
                asic_info = amdsmi_interface.amdsmi_get_gpu_asic_info(device_handle)
                if asic_info.get("oam_id") != 0:
                    continue
                return device_handle
            except amdsmi_exception.AmdSmiLibraryException as e:
                logging.debug(f"Failed to get info for processor handle: {e.get_error_info()}")
                continue
        # If no matching processor was found
        raise amdsmi_exception.AmdSmiLibraryException(
            amdsmi_interface.amdsmi_wrapper.AMDSMI_STATUS_NOT_FOUND
        )

    # amdgpu pm_dev_attr capability bit (enum amdgpu_pm_dev_attr): this device
    # is the baseboard/system metrics manager. Keep the bit numbering in sync
    # with kPmDevAttrNodeManager in src/amd_smi/amd_smi.cc.
    PM_DEV_ATTR_SYS_METRICS_MANAGER = 1 << 1

    def get_pm_dev_attr(self, device_handle):
        """Read a device's pm_dev_attr capability bitmask from sysfs.

        Args:
            device_handle: Device handle to query
        Returns:
            int: pm_dev_attr bitmask, or None when unavailable (older ASICs)
        """
        try:
            enumeration_info = amdsmi_interface.amdsmi_get_gpu_enumeration_info(device_handle)
            drm_card = enumeration_info.get("drm_card")
            if not isinstance(drm_card, int):
                return None
            pm_dev_attr_path = f"/sys/class/drm/card{drm_card}/device/pm_dev_attr"
            with open(pm_dev_attr_path, "r", encoding="utf-8") as attr_file:
                return int(attr_file.read().strip(), 0)
        except (amdsmi_exception.AmdSmiLibraryException, OSError, ValueError) as e:
            logging.debug(f"Unable to read pm_dev_attr: {e}")
            return None

    def get_baseboard_device_handle(self):
        """Get the device handle that owns baseboard telemetry.

        Newer ASICs mark the owner via the pm_dev_attr SYS_METRICS_MANAGER bit;
        older ASICs do not expose pm_dev_attr and fall back to the OAM ID 0 device.

        Args:
            None
        Returns:
            device_handle: The device handle that owns baseboard telemetry
        Raises:
            AmdSmiLibraryException: If the operation fails or no matching handle is found
        """
        saw_pm_dev_attr = False
        for device_handle in amdsmi_interface.amdsmi_get_processor_handles():
            pm_dev_attr = self.get_pm_dev_attr(device_handle)
            if pm_dev_attr is None:
                continue
            saw_pm_dev_attr = True
            if pm_dev_attr & self.PM_DEV_ATTR_SYS_METRICS_MANAGER:
                return device_handle
        if saw_pm_dev_attr:
            # pm_dev_attr is supported but no device owns baseboard telemetry;
            # NOT_SUPPORTED matches amdsmi_get_node_handle() for this case
            raise amdsmi_exception.AmdSmiLibraryException(
                amdsmi_interface.amdsmi_wrapper.AMDSMI_STATUS_NOT_SUPPORTED
            )
        return self.get_oam_0_device_handle()

    def run_device_subcommand(self, subcommand, args, **device_kwarg):
        """Run one device's subcommand as part of a multi-device loop.

        Safety net for the record-then-finalize model: a DEVICE-severity failure
        (or a raw library error that a handler forgot to convert) is recorded and
        we keep going to the next device. A FATAL failure propagates and aborts
        the whole command, as intended.
        """
        try:
            subcommand(args, multiple_devices=True, **device_kwarg)
        except amdsmi_cli_exceptions.AmdSmiException as e:
            if e.severity != amdsmi_cli_exceptions.AmdSmiErrorSeverity.DEVICE:
                raise
            # A device-scoped CLI error; prefer its underlying library status
            # code when present so it matches the record-and-return path.
            if hasattr(e, "amdsmi_lib_code"):
                self.error_collector.record_library_error(e.amdsmi_lib_code)
            else:
                self.error_collector.record(e.value)
        except amdsmi_exception.AmdSmiLibraryException as e:
            # Backstops any handler that let a library error escape; record_or_raise
            # owns the NO_PERM-is-command-wide rule the handlers apply themselves.
            self.record_or_raise(e)

    # CPER-specific detail text for the statuses amdsmi_get_afids_from_cper can
    # return. Anything else falls back to the generic library message.
    CPER_DECODE_MESSAGES = {
        amdsmi_interface.amdsmi_wrapper.AMDSMI_STATUS_INVAL: "Invalid CPER file input",
        amdsmi_interface.amdsmi_wrapper.AMDSMI_STATUS_UNEXPECTED_SIZE: "Unexpected CPER file data size",
        amdsmi_interface.amdsmi_wrapper.AMDSMI_STATUS_UNEXPECTED_DATA: "Unexpected data in the CPER file",
        amdsmi_interface.amdsmi_wrapper.AMDSMI_STATUS_NOT_SUPPORTED: "AFID decoding is not supported",
    }

    def build_afid_record(self, cper_file, output_format, afids=None, code=None):
        """Build one AFID result record, shared by ``ras --afid`` and ``ras --cper``.

        ``code=None`` means a successful decode; otherwise it is the failing
        AMDSMI_STATUS_*. ``afids`` stays a list so JSON consumers keep indexing
        and len()-ing it; ``decode_failed`` stays alongside the newer
        status/message/code fields so pre-existing consumers keep working.
        """
        if code is None:
            return {
                "cper_file": str(cper_file),
                "afids": list(afids) if afids else [],
                "decode_failed": False,
                "status": "AMDSMI_STATUS_SUCCESS",
                "message": "Success",
                "code": 0,
            }
        exc = amdsmi_cli_exceptions.AmdSmiLibraryErrorException(
            output_format, code, detail=self.CPER_DECODE_MESSAGES.get(code)
        )
        return {
            "cper_file": str(cper_file),
            "afids": [],
            "decode_failed": True,
            "status": exc.status_name,
            "message": exc.status_message,
            "code": exc.value,
        }

    @staticmethod
    def afid_cell(record):
        """Render one record's ``afids`` column for the human/CSV tables."""
        if record["decode_failed"]:
            return f"[{record['status']}] {record['message']}"
        return " ".join(map(str, record["afids"])) if record["afids"] else "N/A"

    def record_or_raise(self, exception, context=None):
        """Record a per-device library failure, or raise when it is command-wide.

        NO_PERM means the user needs elevation, which affects every device, so it
        aborts instead of being recorded per device and retried. Every other status
        is device-scoped: record it and let the caller continue.

        Returns the per-device message when *context* names the device (e.g.
        ``"CPU 3"``), so a caller can store it wherever it collects output.
        """
        if exception.get_error_code() == amdsmi_interface.amdsmi_wrapper.AMDSMI_STATUS_NO_PERM:
            raise PermissionError("Command requires elevation") from exception
        self.error_collector.record_library_error(exception.get_error_code())
        if context is None:
            return None
        return f"Error occurred for {context} - {exception.get_error_info()}"

    def store_device_error(self, logger, device, key, message, exception=None, code=None):
        """Show a per-device error AND record it for the final exit code.

        Record-then-finalize helper: fuses "show" + "count" so a per-device
        branch can't display an error but forget to record it (which silently
        leaves the exit code at 0). Pass ``exception=`` for a library failure
        (surfaces its AMDSMI_STATUS_*) or ``code=`` for a CLI-level failure.
        Iteration continues.

        When to use what:
          - success             -> logger.store_output(...); do NOT record.
          - per-device failure  -> store_device_error(exception=e | code=X)   <- prefer this
          - system-wide (gtt)   -> logger.output[key]=... + error_collector.record_library_error(...)
          - aggregated dict     -> record per failing sub-step, one store_output at the end
            (e.g. reset --clocks)

        exception= (record_library_error) = a caught AmdSmiLibraryException;
        code= (record) = a CLI decision with no library call.
        """
        if exception is None and code is None:
            raise TypeError(
                "store_device_error requires exception= (library failure) or "
                "code= (CLI failure); showing an error without recording it "
                "would leave the exit code at 0"
            )
        logger.store_output(device, key, message)
        if exception is not None:
            self.error_collector.record_library_error(exception.get_error_code())
        else:
            self.error_collector.record(code)

    def handle_gpus(self, args, logger, subcommand):
        """This function will run execute the subcommands based on the number
            of gpus passed in via args.
        params:
            args - argparser args to pass to subcommand
            current_platform_args (list) - GPU supported platform arguments
            current_platform_values (list) - GPU supported values for the arguments
            logger (AMDSMILogger) - Logger to print out output
            subcommand (AMDSMICommands) - Function that can handle multiple gpus

        return:
            tuple(bool, device_handle) :
                bool - True if executed subcommand for multiple devices
                device_handle - Return the device_handle if the list of devices is a length of 1
            (handled_multiple_gpus, device_handle)

        """
        if isinstance(args.gpu, list):
            if len(args.gpu) > 1:
                for device_handle in args.gpu:
                    # Record per-device failures and keep going.
                    self.run_device_subcommand(subcommand, args, gpu=device_handle)
                logger.print_output(multiple_device_enabled=True)
                return True, args.gpu
            elif len(args.gpu) == 1:
                args.gpu = args.gpu[0]
                return False, args.gpu
            else:
                logging.debug("args.gpu has an empty list")
                return True, args.gpu
        else:
            return False, args.gpu

    def handle_ainics(self, args, logger, subcommand):
        """This function will run execute the subcommands based on the number
            of nics passed in via args.
        params:
            args - argparser args to pass to subcommand
            current_platform_args (list) - nic supported platform arguments
            current_platform_values (list) - nic supported values for the arguments
            logger (AMDSMILogger) - Logger to print out output
            subcommand (AMDSMICommands) - Function that can handle multiple nics

        return:
            tuple(bool, device_handle) :
                bool - True if executed subcommand for multiple devices
                device_handle - Return the device_handle if the list of devices is a length of 1
            (handled_multiple_gpus, device_handle)

        """

        if isinstance(args.nic, list):
            if len(args.nic) > 1:
                for device_handle in args.nic:
                    device_type = amdsmi_interface.amdsmi_get_processor_type(device_handle)
                    if (
                        device_type["processor_type"]
                        == amdsmi_interface.AmdSmiProcessorType(
                            amdsmi_interface.amdsmi_wrapper.AMDSMI_PROCESSOR_TYPE_AMD_NIC
                        ).name
                    ):
                        self.run_device_subcommand(subcommand, args, nic=device_handle)

                logger.print_output(multiple_device_enabled=True)
                return True, args.nic
            elif len(args.nic) == 1:
                args.nic = args.nic[0]
                return False, args.nic
            else:
                logging.debug("args.nic has an empty list")
                return True, args.nic
        else:
            return False, args.nic

    def handle_cpus(self, args, logger, subcommand):
        """This function will run execute the subcommands based on the number
            of cpus passed in via args.
        params:
            args - argparser args to pass to subcommand
            logger (AMDSMILogger) - Logger to print out output
            subcommand (AMDSMICommands) - Function that can handle multiple gpus

        return:
            tuple(bool, device_handle) :
                bool - True if executed subcommand for multiple devices
                device_handle - Return the device_handle if the list of devices is a length of 1
            (handled_multiple_gpus, device_handle)

        """
        if isinstance(args.cpu, list):
            if len(args.cpu) > 1:
                for device_handle in args.cpu:
                    # Record per-device failures and keep going.
                    self.run_device_subcommand(subcommand, args, cpu=device_handle)
                logger.print_output(multiple_device_enabled=True)
                return True, args.cpu
            elif len(args.cpu) == 1:
                args.cpu = args.cpu[0]
                return False, args.cpu
            else:
                logging.debug("args.cpu has empty list")
                # Callers ignore the 2nd value whenever the 1st is True; matches handle_gpus.
                return True, args.cpu
        else:
            return False, args.cpu

    def handle_cores(self, args, logger, subcommand):
        """This function will run execute the subcommands based on the number
            of cores passed in via args.
        params:
            args - argparser args to pass to subcommand
            logger (AMDSMILogger) - Logger to print out output
            subcommand (AMDSMICommands) - Function that can handle multiple gpus

        return:
            tuple(bool, device_handle) :
                bool - True if executed subcommand for multiple devices
                device_handle - Return the device_handle if the list of devices is a length of 1
            (handled_multiple_gpus, device_handle)

        """
        if isinstance(args.core, list):
            if len(args.core) > 1:
                for device_handle in args.core:
                    # Record per-device failures and keep going.
                    self.run_device_subcommand(subcommand, args, core=device_handle)
                logger.print_output(multiple_device_enabled=True)
                return True, args.core
            elif len(args.core) == 1:
                args.core = args.core[0]
                return False, args.core
            else:
                logging.debug("args.core has empty list")
                # Callers ignore the 2nd value whenever the 1st is True; matches handle_gpus.
                return True, args.core
        else:
            return False, args.core

    # The below handle_nodes function is currently unused as only node 0 is supported.
    # Marked as a private function until it is needed in the future.
    def _handle_nodes(self, args, logger, subcommand):
        """This function will run execute the subcommands based on the number
            of nodes passed in via args.
        params:
            args - argparser args to pass to subcommand
            current_platform_args (list) - GPU supported platform arguments
            current_platform_values (list) - GPU supported values for the arguments
            logger (AMDSMILogger) - Logger to print out output
            subcommand (AMDSMICommands) - Function that can handle multiple gpus

        return:
            tuple(bool, device_handle) :
                bool - True if executed subcommand for multiple devices
                device_handle - Return the device_handle if the list of devices is a length of 1
            (handled_multiple_nodes, device_handle)

        """
        if isinstance(args.node, list):
            if len(args.node) > 1:
                for node_handle in args.node:
                    # Handle multiple_devices to print all output at once
                    subcommand(args, multiple_devices=True, node=node_handle)
                logger.print_output(multiple_device_enabled=True)
                return True, args.node
            elif len(args.node) == 1:
                args.node = args.node[0]
                return False, args.node
            else:
                logging.debug("args.node has an empty list")
        else:
            return False, args.node

    def handle_watch(self, args, subcommand, logger):
        """This function will run the subcommand multiple times based
            on the passed watch, watch_time, and iterations passed in.
        params:
            args - argparser args to pass to subcommand
            subcommand (AMDSMICommands) - Function that can handle
                watching output (Currently: metric & process)
            logger (AMDSMILogger) - Logger for accessing config values
        return:
            Nothing
        """
        # Set the values for watching as the args will cleared
        watch = args.watch
        watch_time = args.watch_time
        iterations = args.iterations

        # Set the args values to None so we don't loop recursively
        args.watch = None
        args.watch_time = None
        args.iterations = None

        # Set the signal handler to flush a delmiter to file if the format is json
        print("'CTRL' + 'C' to stop watching output:")
        if watch_time:  # Run for set amount of time
            iterations_ran = 0
            end_time = time.time() + watch_time
            while time.time() <= end_time:
                subcommand(args, watching_output=True)
                # Handle iterations limit
                iterations_ran += 1
                if iterations is not None:
                    if iterations <= iterations_ran:
                        break
                time.sleep(watch)
        elif iterations is not None:  # Run for a set amount of iterations
            for iteration in range(iterations):
                subcommand(args, watching_output=True)
                if iteration == iterations - 1:  # Break on iteration completion
                    break
                time.sleep(watch)
        else:  # Run indefinitely as watch_time and iterations are not set
            while True:
                subcommand(args, watching_output=True)
                time.sleep(watch)

        return 1

    def get_gpu_id_from_device_handle(self, input_device_handle):
        """Get the gpu index from the device_handle.
        amdsmi_get_processor_handles() returns the list of device_handles in order of gpu_index
        """
        device_handles = amdsmi_interface.amdsmi_get_processor_handles()
        for gpu_index, device_handle in enumerate(device_handles):
            if input_device_handle.value == device_handle.value:
                return gpu_index
        raise amdsmi_exception.AmdSmiParameterException(
            input_device_handle,
            amdsmi_interface.amdsmi_wrapper.amdsmi_processor_handle,
            "Unable to find gpu ID from device_handle",
        )

    def get_ainic_id_from_device_handle(self, input_device_handle):
        """Get the ainic index from the device_handle.
        get_ainic_handles() returns the list of device_handles in order of ainic_index
        """
        device_handles = self.get_ainic_handles()
        if len(device_handles) == 0:
            return -1
        for nic_index, device_handle in enumerate(device_handles):
            if input_device_handle.value == device_handle.value:
                return nic_index
        raise amdsmi_exception.AmdSmiParameterException(
            input_device_handle,
            amdsmi_interface.amdsmi_wrapper.amdsmi_processor_handle,
            "Unable to find nic ID from device_handle",
        )

    def get_cpu_id_from_device_handle(self, input_device_handle):
        """Get the cpu index from the device_handle.
        amdsmi_interface.amdsmi_get_cpu_handles() returns the list of device_handles in order of cpu_index
        """
        ret = amdsmi_interface.amdsmi_get_cpu_handles()
        device_handles = ret["processor_handles"]
        for cpu_index, device_handle in enumerate(device_handles):
            if input_device_handle.value == device_handle.value:
                return cpu_index
        raise amdsmi_exception.AmdSmiParameterException(
            input_device_handle,
            amdsmi_interface.amdsmi_wrapper.amdsmi_processor_handle,
            "Unable to find cpu ID from device_handle",
        )

    def get_core_id_from_device_handle(self, input_device_handle):
        """Get the core index from the device_handle.
        amdsmi_interface.amdsmi_get_cpu_handles() returns the list of device_handles in order of cpu_index
        """
        device_handles = amdsmi_interface.amdsmi_get_cpucore_handles()
        for core_index, device_handle in enumerate(device_handles):
            if input_device_handle.value == device_handle.value:
                return core_index
        raise amdsmi_exception.AmdSmiParameterException(
            input_device_handle,
            amdsmi_interface.amdsmi_wrapper.amdsmi_processor_handle,
            "Unable to find core ID from device_handle",
        )

    def get_amd_gpu_bdfs(self):
        """Return a list of GPU BDFs visible to amdsmi

        Returns:
            list[BDF]: List of GPU BDFs
        """
        gpu_bdfs = []
        device_handles = amdsmi_interface.amdsmi_get_processor_handles()

        for device_handle in device_handles:
            bdf = amdsmi_interface.amdsmi_get_gpu_device_bdf(device_handle)
            gpu_bdfs.append(bdf)

        return gpu_bdfs

    def get_apu_memory_type_and_name(self, device_handle, gpu_id=None):
        """Determine the appropriate memory type for APU devices

        For APU devices, compare VRAM and GTT totals and return the larger one.
        For discrete GPUs, return VRAM.

        Args:
            device_handle: GPU device handle
            gpu_id: Optional GPU ID for logging purposes

        Returns:
            tuple: (memory_type, memory_type_name) where memory_type is AmdSmiMemoryType enum
                   and memory_type_name is string ("VRAM" or "GTT")
        """
        # Default to VRAM
        mem_type = amdsmi_interface.AmdSmiMemoryType.VRAM
        mem_type_name = "VRAM"

        if gpu_id is None:
            try:
                gpu_id = self.get_gpu_id_from_device_handle(device_handle)
            except:
                gpu_id = "unknown"

        try:
            # Check ASIC info flags to see if it's an APU (AMDGPU_IDS_FLAGS_FUSION = 0x1)
            asic_info = amdsmi_interface.amdsmi_get_gpu_asic_info(device_handle)
            if "flags" in asic_info and (asic_info["flags"] & 0x1):
                # For APUs, compare VRAM and GTT totals and use the larger one
                try:
                    vram_total_check = amdsmi_interface.amdsmi_get_gpu_memory_total(
                        device_handle, amdsmi_interface.AmdSmiMemoryType.VRAM
                    ) // (1024 * 1024)
                    gtt_total_check = amdsmi_interface.amdsmi_get_gpu_memory_total(
                        device_handle, amdsmi_interface.AmdSmiMemoryType.GTT
                    ) // (1024 * 1024)

                    if gtt_total_check > vram_total_check:
                        mem_type = amdsmi_interface.AmdSmiMemoryType.GTT
                        mem_type_name = "GTT"
                    logging.debug(
                        "APU detected for gpu %s, using %s (VRAM: %d MB, GTT: %d MB)",
                        gpu_id,
                        mem_type_name,
                        vram_total_check,
                        gtt_total_check,
                    )
                except amdsmi_exception.AmdSmiLibraryException as e:
                    logging.debug(
                        "Failed to compare memory types for APU gpu %s, defaulting to VRAM | %s",
                        gpu_id,
                        e.get_error_info(),
                    )
        except amdsmi_exception.AmdSmiLibraryException as e:
            logging.debug(
                "Failed to get ASIC info for gpu %s, defaulting to VRAM | %s",
                gpu_id,
                e.get_error_info(),
            )

        return mem_type, mem_type_name

    def is_amd_device(self, device_handle):
        """Return whether the specified device is an AMD device or not

        param device: DRM device identifier
        """
        # Get card vendor id
        asic_info = amdsmi_interface.amdsmi_get_gpu_asic_info(device_handle)
        try:
            vendor_value = int(asic_info["vendor_id"], 16)
            return vendor_value == AMD_VENDOR_ID
        except:
            return False

    def device_has_ualink(self, device_handle):
        """Check if device has ualink sysfs directory.

        Args:
            device_handle: GPU device handle

        Returns:
            bool: True if /sys/class/drm/<card>/device/ualink/ exists
        """
        try:
            bdf_str = amdsmi_interface.amdsmi_get_gpu_device_bdf(device_handle)
            drm_path = "/sys/class/drm"

            for card in os.listdir(drm_path):
                if not card.startswith("card"):
                    continue
                uevent_path = os.path.join(drm_path, card, "device", "uevent")
                if not os.path.exists(uevent_path):
                    continue

                with open(uevent_path) as f:
                    for line in f:
                        if (
                            line.startswith("PCI_SLOT_NAME=")
                            and line.split("=")[1].strip() == bdf_str
                        ):
                            ualink_path = os.path.join(drm_path, card, "device", "ualink")
                            return os.path.isdir(ualink_path)
            return False
        except Exception:
            return False

    def get_perf_levels(self):
        perf_levels_str = [clock.name for clock in amdsmi_interface.AmdSmiDevPerfLevel]
        perf_levels_int = list(set(clock.value for clock in amdsmi_interface.AmdSmiDevPerfLevel))
        return perf_levels_str, perf_levels_int

    def get_ptl_values(self):
        ptl_values_str = [ptl.name for ptl in amdsmi_interface.AmdSmiPtlData]
        ptl_values_int = list(set(ptl.name for ptl in amdsmi_interface.AmdSmiPtlData))
        return ptl_values_str, ptl_values_int

    def get_accelerator_partition_profile_config(self):
        device_handles = amdsmi_interface.amdsmi_get_processor_handles()
        accelerator_partition_profiles = {
            "profile_indices": [],
            "profile_types": [],
            "memory_caps": [],
        }
        for dev in device_handles:
            try:
                profile = amdsmi_interface.amdsmi_get_gpu_accelerator_partition_profile_config(dev)
                num_profiles = profile["num_profiles"]
                for p in range(num_profiles):
                    accelerator_partition_profiles["profile_indices"].append(
                        str(profile["profiles"][p]["profile_index"])
                    )
                    accelerator_partition_profiles["profile_types"].append(
                        profile["profiles"][p]["profile_type"]
                    )
                    accelerator_partition_profiles["memory_caps"].append(
                        profile["profiles"][p]["memory_caps"]
                    )
                break  # Only need to get the profiles for one device
            except amdsmi_interface.AmdSmiLibraryException as e:
                logging.debug(
                    f"AMDSMIHelpers.get_accelerator_partition_profile_config - Unable to get accelerator partition profile config for device {dev}: {str(e)}"
                )
                if e.err_code == amdsmi_interface.amdsmi_wrapper.AMDSMI_STATUS_NOT_SUPPORTED:
                    logging.debug(
                        f"AMDSMIHelpers.get_accelerator_partition_profile_config - Device {dev} does not support accelerator partition profiles"
                    )
                    return accelerator_partition_profiles
                break
            except Exception as e:
                logging.debug(
                    f"AMDSMIHelpers.get_accelerator_partition_profile_config - Unexpected error occurred --> Unable to get accelerator partition profile config for device {dev}: {str(e)}"
                )
                break
        return accelerator_partition_profiles

    def estimate_accelerator_partition_profile_indicies(self):
        """Best-effort profile_type/profile_index pairing, used only when real
        profiles can't be enumerated: not running as root (enumeration itself
        needs sudo), or a device that doesn't support accelerator partitioning
        at all. Assumes the driver's fixed SPX,DPX,TPX,QPX,CPX order, which the
        CLI can't verify without querying the device -- an actual set attempt
        is still validated by the amdsmi library/driver against the real
        hardware either way. This estimate also feeds the CLI's hint text for
        an invalid -C value.
        """
        estimated_profiles = {"profile_indices": [], "profile_types": []}
        i = 0
        for name in amdsmi_interface.AmdSmiComputePartitionType.__members__:
            if name != "INVALID":
                estimated_profiles["profile_types"].append(name)
                estimated_profiles["profile_indices"].append(str(i))
                i += 1
        return estimated_profiles

    def get_accelerator_choices_types_indices(self):
        # (choices, accelerator_profiles_dict)
        if os.geteuid() != 0:
            # Not root: profile INDEX values need sudo to enumerate, so estimate them.
            logging.debug(
                "AMDSMIHelpers.get_accelerator_choices_types_indices - Not root, estimating partition profiles"
            )
            estimated_profiles = self.estimate_accelerator_partition_profile_indicies()
            compute_partitions_list = (
                estimated_profiles["profile_types"] + estimated_profiles["profile_indices"]
            )
            return (compute_partitions_list, estimated_profiles)

        logging.debug(
            "AMDSMIHelpers.get_accelerator_choices_types_indices - Root, getting accelerator partition profiles"
        )
        accelerator_partition_profiles = self.get_accelerator_partition_profile_config()
        if len(accelerator_partition_profiles["profile_types"]) != 0:
            compute_partitions_list = (
                accelerator_partition_profiles["profile_types"]
                + accelerator_partition_profiles["profile_indices"]
            )
            return (compute_partitions_list, accelerator_partition_profiles)
        # Device doesn't support partitioning; fall back to the same estimate.
        estimated_profiles = self.estimate_accelerator_partition_profile_indicies()
        compute_partitions_list = (
            estimated_profiles["profile_types"] + estimated_profiles["profile_indices"]
        )
        return (compute_partitions_list, estimated_profiles)

    def get_memory_partition_types(self):
        memory_partitions_str = [
            partition.name for partition in amdsmi_interface.AmdSmiMemoryPartitionType
        ]
        if "UNKNOWN" in memory_partitions_str:
            memory_partitions_str.remove("UNKNOWN")
        return memory_partitions_str

    def get_clock_types(self):
        clock_types_str = [clock.name for clock in amdsmi_interface.AmdSmiClkType]
        clock_types_int = list(set(clock.value for clock in amdsmi_interface.AmdSmiClkType))
        return clock_types_str, clock_types_int

    def get_power_profiles(self):
        return list(self.get_power_profile_name_mapping().keys())

    def get_power_profile_name_mapping(self):
        """Returns dict mapping friendly names to enum values"""
        return {
            "CUSTOM": amdsmi_interface.AmdSmiPowerProfilePresetMasks.CUSTOM_MASK,
            "VIDEO": amdsmi_interface.AmdSmiPowerProfilePresetMasks.VIDEO_MASK,
            "POWER_SAVING": amdsmi_interface.AmdSmiPowerProfilePresetMasks.POWER_SAVING_MASK,
            "COMPUTE": amdsmi_interface.AmdSmiPowerProfilePresetMasks.COMPUTE_MASK,
            "VR": amdsmi_interface.AmdSmiPowerProfilePresetMasks.VR_MASK,
            "3D_FULL_SCREEN": amdsmi_interface.AmdSmiPowerProfilePresetMasks.THREE_D_FULL_SCR_MASK,
            "BOOTUP_DEFAULT": amdsmi_interface.AmdSmiPowerProfilePresetMasks.BOOTUP_DEFAULT,
        }

    def get_profile_name_from_mask(self, mask):
        """Convert mask value to friendly name"""
        reverse_mapping = {v: k for k, v in self.get_power_profile_name_mapping().items()}
        return reverse_mapping.get(mask, "UNKNOWN")

    def parse_available_profiles(self, available_profiles_bitfield):
        """Extract list of profile names from bitfield"""
        profiles = []
        for name, mask in self.get_power_profile_name_mapping().items():
            if available_profiles_bitfield & mask:
                profiles.append(name)
        return profiles

    def get_perf_det_levels(self):
        perf_det_level_str = [level.name for level in amdsmi_interface.AmdSmiDevPerfLevel]
        if "UNKNOWN" in perf_det_level_str:
            perf_det_level_str.remove("UNKNOWN")
        return perf_det_level_str

    def get_power_caps(self):
        device_handles = amdsmi_interface.amdsmi_get_processor_handles()
        power_limit_types = {
            "ppt0": {
                "power_cap_min": amdsmi_interface.MaxUIntegerTypes.UINT64_T,
                "power_cap_max": 0,
            },
            "ppt1": {
                "power_cap_min": amdsmi_interface.MaxUIntegerTypes.UINT64_T,
                "power_cap_max": 0,
            },
        }

        for dev in device_handles:
            try:
                power_cap_types = amdsmi_interface.amdsmi_get_supported_power_cap(dev)
                for sensor in power_cap_types["sensor_inds"]:
                    power_cap_info = amdsmi_interface.amdsmi_get_power_cap_info(dev, sensor)
                    if power_cap_info["max_power_cap"] != "N/A" and (
                        power_cap_info["max_power_cap"]
                        > power_limit_types[f"ppt{sensor}"]["power_cap_max"]
                    ):
                        power_limit_types[f"ppt{sensor}"]["power_cap_max"] = power_cap_info[
                            "max_power_cap"
                        ]
                    if power_cap_info["min_power_cap"] != "N/A" and (
                        power_cap_info["min_power_cap"]
                        < power_limit_types[f"ppt{sensor}"]["power_cap_min"]
                    ):
                        power_limit_types[f"ppt{sensor}"]["power_cap_min"] = power_cap_info[
                            "min_power_cap"
                        ]
            except (amdsmi_interface.AmdSmiLibraryException, KeyError) as e:
                logging.debug(
                    f"AMDSMIHelpers.get_power_caps - Unable to get power cap info for device {dev}: {str(e)}"
                )
                continue

        # If we never found a real min or max, set them to N/A
        for ppt_key in ["ppt0", "ppt1"]:
            if (
                power_limit_types[ppt_key]["power_cap_min"]
                == amdsmi_interface.MaxUIntegerTypes.UINT64_T
            ):
                power_limit_types[ppt_key]["power_cap_min"] = "N/A"
            if power_limit_types[ppt_key]["power_cap_max"] == 0:
                power_limit_types[ppt_key]["power_cap_max"] = "N/A"

        ppt0_power_cap_max = self.format_power_cap(power_limit_types["ppt0"]["power_cap_max"])
        ppt0_power_cap_min = self.format_power_cap(power_limit_types["ppt0"]["power_cap_min"])
        ppt1_power_cap_max = self.format_power_cap(power_limit_types["ppt1"]["power_cap_max"])
        ppt1_power_cap_min = self.format_power_cap(power_limit_types["ppt1"]["power_cap_min"])

        return (ppt0_power_cap_min, ppt0_power_cap_max, ppt1_power_cap_min, ppt1_power_cap_max)

    def format_power_cap(self, value):
        if value != "N/A":
            converted = self.convert_SI_unit(value, AMDSMIHelpers.SI_Unit.MICRO)
            return f"{converted} W"
        return value

    def get_max_node_power_limit(self):
        """Get the platform max NPM node power limit (Watts), for help-text bounds.

        Mirrors get_power_caps(): queried once at parser-build time so
        --node-power-limit's help text can show its valid upper bound. NPM is
        node-wide, so the first device that yields a reading is sufficient.
        """
        for dev in self.get_gpu_handles():
            try:
                node_handle = amdsmi_interface.amdsmi_get_node_handle(dev)
                max_node_power_limit = amdsmi_interface.amdsmi_get_npm_info(node_handle)[
                    "max_node_power_limit"
                ]
                if max_node_power_limit != "N/A":
                    return f"{max_node_power_limit} W"
            except (amdsmi_interface.AmdSmiLibraryException, KeyError) as e:
                logging.debug(
                    f"AMDSMIHelpers.get_max_node_power_limit - Unable to get NPM info for device {dev}: {str(e)}"
                )
                continue
        return "N/A"

    @staticmethod
    def detect_gpu_od(bdf):
        """Detect if a GPU has the gpu_od sysfs interface.

        Args:
            bdf: PCI Bus/Device/Function string (e.g. '0000:26:00.0')

        Returns:
            tuple: (has_gpu_od: bool, gpu_od_path: str or None)
        """
        drm_base = "/sys/class/drm"
        try:
            for card_dir in sorted(os.listdir(drm_base)):
                if not card_dir.startswith("card") or "-" in card_dir:
                    continue
                device_link = os.path.join(drm_base, card_dir, "device")
                try:
                    if bdf in os.readlink(device_link):
                        gpu_od_path = os.path.join(drm_base, card_dir, "device", "gpu_od")
                        return os.path.isdir(gpu_od_path), gpu_od_path
                except OSError:
                    continue
        except OSError:
            pass
        return False, None

    @staticmethod
    def parse_gpu_od_fan_range(gpu_od_path):
        """Parse OD_RANGE min/max from gpu_od sysfs.

        Args:
            gpu_od_path: Path to gpu_od directory

        Returns:
            tuple: (min_pwm, max_pwm) or (None, None) if parsing fails
        """
        try:
            fan_pwm_path = os.path.join(gpu_od_path, "fan_ctrl", "fan_minimum_pwm")
            with open(fan_pwm_path, "r") as f:
                pwm_content = f.read()

            # Parse "OD_RANGE:\nMINIMUM_PWM: <min> <max>"
            for line in pwm_content.splitlines():
                if line.strip().startswith("MINIMUM_PWM:"):
                    parts = line.strip().split()
                    if len(parts) >= 3:
                        return int(parts[1]), int(parts[2])
        except (OSError, IOError, ValueError) as e:
            logging.debug(f"AMDSMIHelpers.parse_gpu_od_fan_range - Failed to parse OD_RANGE: {e}")
        return None, None

    def get_fan_support(self):
        """Check if fan control is supported and return dynamic range info for all devices.

        This method reads actual OD_RANGE values from sysfs for gpu_od GPUs and falls
        back to the legacy hwmon range. Results are cached to improve CLI performance.

        Returns:
            str: Range description for all GPUs, "N/A" if not supported.
            Examples:
                Single GPU: "20-100 or 0-100%"
                Multiple GPUs with same range: "20-100 or 0-100%"
                Multiple GPUs with different ranges (multi-line):
                    "\n  GPU 0: 0-255 or 0-100%\n  GPU 1: 20-100 or 0-100%"
        """
        # Use cached result if available to avoid repeated sysfs reads
        if hasattr(self, "_fan_support_cache"):
            return self._fan_support_cache

        device_handles = amdsmi_interface.amdsmi_get_processor_handles()
        gpu_ranges = []

        for idx, dev in enumerate(device_handles):
            try:
                # Check if fan control is supported
                _ = amdsmi_interface.amdsmi_get_gpu_fan_speed(dev, 0)

                # Advertise the range the set path validates against: the gpu_od
                # OD_RANGE where present, otherwise the legacy hwmon 0-255
                gpu_bdf = amdsmi_interface.amdsmi_get_gpu_device_bdf(dev)
                has_gpu_od, gpu_od_path = self.detect_gpu_od(gpu_bdf)

                min_speed = None
                if has_gpu_od:
                    min_speed, max_speed = self.parse_gpu_od_fan_range(gpu_od_path)

                if min_speed is not None:
                    gpu_ranges.append((idx, f"{min_speed}-{max_speed} or 0-100%%"))
                else:
                    gpu_ranges.append((idx, "0-255 or 0-100%%"))

            except amdsmi_interface.AmdSmiLibraryException as e:
                if e.err_code == amdsmi_interface.amdsmi_wrapper.AMDSMI_STATUS_NOT_SUPPORTED:
                    logging.debug(
                        f"AMDSMIHelpers.get_fan_support - Device {dev} does not support fan control"
                    )
                    continue
                logging.debug(
                    f"AMDSMIHelpers.get_fan_support - Unable to get fan info for device {dev}: {str(e)}"
                )
                self._fan_support_cache = "N/A"
                return "N/A"
            except Exception as e:
                logging.debug(
                    f"AMDSMIHelpers.get_fan_support - Unexpected error for device {dev}: {str(e)}"
                )
                self._fan_support_cache = "N/A"
                return "N/A"

        if not gpu_ranges:
            self._fan_support_cache = "N/A"
            return "N/A"

        # Check if all GPUs have the same range
        if len(gpu_ranges) == 1:
            # Single GPU - no need to show GPU number
            result = gpu_ranges[0][1]
        elif len(set(r[1] for r in gpu_ranges)) == 1:
            # Multiple GPUs with identical ranges - show once
            result = gpu_ranges[0][1]
        else:
            # Multiple GPUs with different ranges - multi-line format for readability
            # Use 0-based indexing (GPU 0, GPU 1) to match device numbering
            lines = [f"  GPU {idx}: {range_str}" for idx, range_str in gpu_ranges]
            indented_lines = "\n".join(lines)
            result = "\n" + indented_lines

        # Cache the result for future calls
        self._fan_support_cache = result
        return result

    def get_soc_pstates(self):
        device_handles = amdsmi_interface.amdsmi_get_processor_handles()
        soc_pstate_profile_list = []
        for dev in device_handles:
            try:
                soc_pstate_info = amdsmi_interface.amdsmi_get_soc_pstate(dev)
                # Check if 'policies' key exists before accessing it
                if "policies" in soc_pstate_info and soc_pstate_info["policies"]:
                    for policy in soc_pstate_info["policies"]:
                        policy_string = f"{policy['policy_id']}: {policy['policy_description']}"
                        if not policy_string in soc_pstate_profile_list:
                            soc_pstate_profile_list.append(policy_string)
            except amdsmi_interface.AmdSmiLibraryException as e:
                continue
            except KeyError as e:
                logging.debug(
                    f"AMDSMIHelpers.get_soc_pstates - Missing key in soc_pstate_info: {e}"
                )
                continue
        if len(soc_pstate_profile_list) == 0:
            soc_pstate_profile_list.append("N/A")
        return soc_pstate_profile_list

    def get_xgmi_plpd_policies(self):
        device_handles = amdsmi_interface.amdsmi_get_processor_handles()
        xgmi_plpd_profile_list = []
        for dev in device_handles:
            try:
                xgmi_plpd_info = amdsmi_interface.amdsmi_get_xgmi_plpd(dev)
                # Check if 'policies' key exists before accessing it
                if "policies" in xgmi_plpd_info and xgmi_plpd_info["policies"]:
                    for policy in xgmi_plpd_info["policies"]:
                        policy_string = f"{policy['policy_id']}: {policy['policy_description']}"
                        if not policy_string in xgmi_plpd_profile_list:
                            xgmi_plpd_profile_list.append(policy_string)
            except amdsmi_interface.AmdSmiLibraryException as e:
                continue
            except KeyError as e:
                logging.debug(
                    f"AMDSMIHelpers.get_xgmi_plpd_policies - Missing key in xgmi_plpd_info: {e}"
                )
                continue
        if len(xgmi_plpd_profile_list) == 0:
            xgmi_plpd_profile_list.append("N/A")
        return xgmi_plpd_profile_list

    def validate_clock_type(self, input_clock_type):
        valid_clock_types_str, valid_clock_types_int = self.get_clock_types()

        valid_clock_input = False
        if isinstance(input_clock_type, str):
            for clock_type in valid_clock_types_str:
                if input_clock_type.lower() == clock_type.lower():
                    input_clock_type = (
                        clock_type  # Set input_clock_type to enum value in AmdSmiClkType
                    )
                    valid_clock_input = True
                    break
        elif isinstance(input_clock_type, int):
            if input_clock_type in valid_clock_types_int:
                input_clock_type = amdsmi_interface.AmdSmiClkType(input_clock_type)
                valid_clock_input = True

        return valid_clock_input, input_clock_type

    # Memory Size Management Helper Functions (using library functions)

    def gb_to_pages(self, gb):
        """Convert GB to pages.

        Args:
            gb: Size in gigabytes (float)

        Returns:
            int: Number of pages
        """
        page_size = os.sysconf("SC_PAGESIZE")
        bytes_value = gb * (1024**3)
        return int(bytes_value / page_size)

    def pages_to_gb(self, pages):
        """Convert pages to GB.

        Args:
            pages: Number of pages (int)

        Returns:
            float: Size in gigabytes
        """
        page_size = os.sysconf("SC_PAGESIZE")
        bytes_value = pages * page_size
        return bytes_value / (1024**3)

    def read_pending_gtt_pages(self):
        """Read the pending GTT pages_limit written by `amd-smi set --gtt`.

        Returns the integer ``pages_limit`` from the modprobe.d snippet
        produced by ``amdsmi_set_ttm_pages_limit``, which will take effect
        on the next boot once the initramfs picks it up. The file name
        depends on the active TTM module detected by the C++ layer
        (``amdttm``, ``amd-ttm``, or ``ttm``), so all three candidates are
        probed in the same priority order. The ``AMDSMI_TTM_SYSFS_NAME``
        environment variable (when set to one of ``amdttm`` / ``amd_ttm`` /
        ``ttm``) is checked first to mirror the C++ override. Returns
        ``None`` if no candidate file exists, none is readable, or none
        contains a valid ``options <mod> ... pages_limit=<int>`` directive.
        """
        candidates = ["amdttm", "amd-ttm", "ttm"]
        override = os.environ.get("AMDSMI_TTM_SYSFS_NAME", "").strip()
        if override:
            # Mirror C++ ttm_modprobe_name(): sysfs "amd_ttm" -> conf "amd-ttm".
            override_conf = "amd-ttm" if override == "amd_ttm" else override
            if override_conf in candidates:
                candidates.remove(override_conf)
            candidates.insert(0, override_conf)

        pattern = re.compile(r"^\s*options\s+\S+\s+.*?pages_limit\s*=\s*(\d+)", re.MULTILINE)
        for name in candidates:
            path = "/etc/modprobe.d/" + name + ".conf"
            try:
                with open(path, "r") as f:
                    content = f.read()
            except (OSError, IOError):
                continue
            m = pattern.search(content)
            if not m:
                continue
            try:
                return int(m.group(1))
            except ValueError:
                continue
        return None

    def _read_confirmation(self, question, auto_respond=False):
        """Read an answer to a confirmation prompt.

        A closed stdin returns "", which matches no caller's accept-list and so
        takes the same decline branch as answering "no" -- exiting USER_ABORTED
        rather than raising EOFError at the prompt. Callers must abort in that
        branch; this returns an answer, it does not exit.

        @param question: Prompt to display when there is no automatic response
        @param auto_respond: Response to automatically provide for all prompts
        """
        if auto_respond:
            return auto_respond
        try:
            return input(question)
        except EOFError:
            return ""

    def confirm_out_of_spec_warning(self, auto_respond=False):
        """Print the warning for running outside of specification and prompt user to accept the terms.

        @param auto_respond: Response to automatically provide for all prompts
        """
        print("""
            ******WARNING******\n
            Operating your AMD GPU outside of official AMD specifications or outside of
            factory settings, including but not limited to the conducting of overclocking,
            over-volting or under-volting (including use of this interface software,
            even if such software has been directly or indirectly provided by AMD or otherwise
            affiliated in any way with AMD), may cause damage to your AMD GPU, system components
            and/or result in system failure, as well as cause other problems.
            DAMAGES CAUSED BY USE OF YOUR AMD GPU OUTSIDE OF OFFICIAL AMD SPECIFICATIONS OR
            OUTSIDE OF FACTORY SETTINGS ARE NOT COVERED UNDER ANY AMD PRODUCT WARRANTY AND
            MAY NOT BE COVERED BY YOUR BOARD OR SYSTEM MANUFACTURER'S WARRANTY.
            Please use this utility with caution.
            """)
        user_input = self._read_confirmation("Do you accept these terms? [y/n] ", auto_respond)
        if user_input in ["y", "Y", "yes", "Yes", "YES"]:
            return
        else:
            print("Confirmation not given. Exiting without setting value", file=sys.stderr)
            sys.exit(int(amdsmi_cli_exceptions.AmdSmiExitCode.USER_ABORTED))

    def confirm_changing_memory_partition_gpu_reload_warning(self, auto_respond=False):
        """Print the warning for running outside of specification and prompt user to accept the terms.

        :param autoRespond: Response to automatically provide for all prompts
        """

        print("""
            ******WARNING******\n
            After changing memory (NPS) partition modes, users MUST restart
            (reload) the AMD GPU driver. Use modprobe to reload the driver:

                sudo modprobe -r amdgpu
                sudo modprobe amdgpu

            This change is intended to allow users the ability to control when is
            the best time to restart the AMD GPU driver, as it may not be desired
            to restart the AMD GPU driver immediately after changing the
            memory (NPS) partition mode.

            Please reload the AMD GPU driver AFTER successfully
            changing the memory (NPS) partition mode. A successful driver reload
            is REQUIRED in order to complete updating ALL GPUs in the hive to
            the requested partition mode.

            A requested mode stays pending until the next driver reload.
            Requesting the current mode cancels a pending mode.

            ******REMINDER******
            In order to reload the AMD GPU driver, users MUST quit all GPU
            workloads across all devices.
            """)

        user_input = self._read_confirmation("Do you accept these terms? [Y/N] ", auto_respond)
        if user_input in ["Yes", "yes", "y", "Y", "YES"]:
            print("")
            return
        else:
            print("Confirmation not given. Exiting without setting value")
            sys.exit(int(amdsmi_cli_exceptions.AmdSmiExitCode.USER_ABORTED))

    def confirm_gpu_reset_warning(self, message, auto_respond=False):
        """Warn which GPUs a reset will take down and exit unless the user answers yes.

        @param message: Which GPUs will be reset
        @param auto_respond: Response to automatically provide for all prompts
        """
        print(f"\n******WARNING******\n{message}\n")
        user_input = self._read_confirmation("Do you want to proceed? [y/n] ", auto_respond)
        if user_input.strip().lower() in ["y", "yes"]:
            return
        print("Confirmation not given. Exiting without resetting GPU", file=sys.stderr)
        sys.exit(int(amdsmi_cli_exceptions.AmdSmiExitCode.USER_ABORTED))

    def is_valid_profile(self, profile):
        profile_presets = (
            amdsmi_interface.amdsmi_wrapper.amdsmi_power_profile_preset_masks_t__enumvalues
        )
        if profile in profile_presets:
            return True, profile_presets[profile]
        else:
            return False, profile_presets.values()

    def convert_bytes_to_readable(self, bytes_input, format_length=None):
        if isinstance(bytes_input, str):
            return "N/A"
        for unit in ["B", "KB", "MB", "GB", "TB", "PB", "EB", "ZB"]:
            if abs(bytes_input) < 1024:
                if format_length is not None:
                    if bytes_input < 10:
                        return f"{bytes_input:4.3f} {unit}"
                    elif bytes_input < 100:
                        return f"{bytes_input:4.2f} {unit}"
                    elif bytes_input < 1000:
                        return f"{bytes_input:4.1f} {unit}"
                    else:
                        return f"{bytes_input:4.0f} {unit}"
                else:
                    return f"{bytes_input:3.1f} {unit}"
            bytes_input /= 1024
        return f"{bytes_input:.1f} YB"

    def convert_time_to_readable(self, time_value, base_unit="us"):
        """Convert time values to readable format, auto-scaling units to keep value under 1000.

        Keeps the numeric value to max 3 digits by bumping units:
        us (microseconds) -> ms (milliseconds) -> s (seconds)

        params:
            time_value - the time value to convert
            base_unit - the base unit of the input ("us" or "ms")
        return:
            str: formatted time string (e.g., "123 us", "45 ms", "2 s")
        """
        if isinstance(time_value, str) or time_value == "N/A":
            return "N/A"

        # Define unit progression
        if base_unit == "us":
            units = [("us", 1), ("ms", 1000), ("s", 1000000)]
        elif base_unit == "ms":
            units = [("ms", 1), ("s", 1000)]
        else:
            return f"{time_value} {base_unit}"

        # Find appropriate unit (keep rounded value under 1000)
        for unit_name, divisor in units:
            scaled_value = time_value / divisor
            rounded_value = round(scaled_value)
            if rounded_value < 1000:
                return f"{rounded_value} {unit_name}"

        # If value is huge, use the largest unit
        unit_name, divisor = units[-1]
        return f"{int(time_value / divisor)} {unit_name}"

    def unit_format(self, logger, value, unit):
        """This function will format output with unit based on the logger output format

        params:
            logger (AMDSMILogger) - Logger to print out output
            value - the value to be formatted
            unit - the unit to be formatted with the value
        return:
            str or dict : formatted output
        """
        if isinstance(value, list):
            formatted_values = []
            for val in value:
                if isinstance(val, str) and val == "N/A":
                    formatted_values.append("N/A")
                else:
                    formatted_values.append(self.unit_format(logger, val, unit))
            return formatted_values
        else:
            if value == "N/A":
                return "N/A"
            if logger.is_json_format():
                if unit:
                    return {"value": value, "unit": unit}
                else:
                    return value
            if logger.is_csv_format():
                # For CSV, return the raw value (number or "N/A"), not a string
                return value
            if logger.is_human_readable_format():
                if unit:
                    return f"{value} {unit}".rstrip()
                else:
                    return f"{value}".rstrip()
            return f"{value}"

    class SI_Unit(float, Enum):
        GIGA = 1000000000  # 10^9
        MEGA = 1000000  # 10^6
        KILO = 1000  # 10^3
        HECTO = 100  # 10^2
        DEKA = 10  # 10^1
        BASE = 1  # 10^0
        DECI = 0.1  # 10^-1
        CENTI = 0.01  # 10^-2
        MILLI = 0.001  # 10^-3
        MICRO = 0.000001  # 10^-6
        NANO = 0.000000001  # 10^-9

    def convert_SI_unit(
        self, val: Union[int, float], unit_in: SI_Unit, unit_out=SI_Unit.BASE
    ) -> Union[int, float]:
        """This function will convert a value into another
         scientific (SI) unit. Defaults unit_out to SI_Unit.BASE

        params:
            val: int or float unit to convert
            unit_in: Requires using SI_Unit to set current value's SI unit (eg. SI_Unit.MICRO)
            unit_out - Requires using SI_Unit to set current value's SI unit
             default value is SI_Unit.BASE (eg. SI_Unit.MICRO)
        return:
            int or float : converted SI unit of value requested, or "N/A" if val is "N/A"
        """
        if val == "N/A":
            return val
        if isinstance(val, float):
            return val * unit_in / unit_out
        elif isinstance(val, int):
            return int(float(val) * unit_in / unit_out)
        else:
            raise TypeError("val must be an int or float")

    def get_pci_device_ids(self) -> Set[str]:
        pci_devices_path = "/sys/bus/pci/devices"
        pci_devices: Set[str] = set()
        for device in os.listdir(pci_devices_path):
            device_path = os.path.join(pci_devices_path, device, "device")
            try:
                with open(device_path, "r") as f:
                    device = f.read().strip()
                    pci_devices.add(device)
            except Exception as _:
                continue
        return pci_devices

    @staticmethod
    def get_pci_devices_without_driver(
        vendor_id, base_classes, driver, pci_devices_path=Path("/sys/bus/pci/devices")
    ):
        """Returns PCI addresses of *vendor_id* functions in *base_classes* that are not
        bound to a driver other than *driver*. Reads sysfs, so it works without the driver.
        """
        devices = []
        for device in sorted(pci_devices_path.glob("*")):
            try:
                if int((device / "vendor").read_text(encoding="ascii"), 16) != vendor_id:
                    continue
                pci_class = int((device / "class").read_text(encoding="ascii"), 16)
            except (OSError, ValueError):
                continue
            # sysfs "class" is 0xBBSSPP; Instinct GPUs (e.g. MI300, MI450) use base class 0x12
            if (pci_class >> 16) not in base_classes:
                continue
            bound = device / "driver"
            if bound.exists() and bound.resolve().name != driver:
                continue  # owned by another driver, e.g. vfio-pci
            devices.append(device.name)
        return devices

    def progressbar(self, it, prefix="", size=60, out=sys.stdout, add_newline=False):
        count = len(it)
        if add_newline:
            print("{}\n".format(prefix), end="\r", file=out, flush=False)
        else:
            print("{}".format(prefix), end="\r", file=out, flush=False)

        def show(j):
            x = int(size * j / count)
            print(
                "[{}{}] {}/{} secs remain".format("█" * x, "." * (size - x), j, count),
                end="\r",
                file=out,
                flush=True,
            )

        show(0)
        for i, item in enumerate(it):
            yield item
            show(i + 1)
        print("\n\n", end="\r", flush=True, file=out)

    def showProgressbar(self, title="", timeInSeconds=13, add_newline=False):
        if title != "":
            title += " "
        for i in self.progressbar(range(timeInSeconds), title, 40, add_newline=add_newline):
            time.sleep(1)

    @lru_cache(maxsize=128)
    def _cached_group_name(self, gid: int) -> str:
        try:
            return grp.getgrgid(gid).gr_name
        except Exception:
            # In containers, the UID may not resolve to a name
            return str(gid)

    @lru_cache(maxsize=128)
    def _cached_user_name(self, uid: int) -> str:
        try:
            return pwd.getpwuid(uid).pw_name
        except Exception:
            # In containers, the GID may not resolve to a name
            return str(uid)

    # Attempt to grab file info
    def _stat_info(self, path: str) -> dict:
        try:
            st = os.stat(path)
            return {
                "uid": st.st_uid,
                "gid": st.st_gid,
                "user": self._cached_user_name(st.st_uid),
                "group": self._cached_group_name(st.st_gid),
            }
        except Exception as e:
            return {"error": str(e)}

    def _has_read_access(self, path: str) -> Tuple[bool, Optional[int], Optional[str]]:
        """
        Check whether the current (real/effective) user can read the given path
        without opening it. Returns (ok:bool, errno_or_None, message_or_None)
        """
        try:
            st = os.stat(path)
        except OSError as e:
            return False, e.errno, e.strerror

        # root can always read
        if os.geteuid() == 0:
            return True, None, None

        # Use os.access to check read permission (including ACLs), so that
        # permissions granted via mechanisms like udev/uaccess are respected.
        if os.access(path, os.R_OK, effective_ids=True):
            return True, None, None

        mode = st.st_mode
        uid = st.st_uid
        gid = st.st_gid

        euid = os.geteuid()
        egid = os.getegid()
        groups = os.getgroups()

        # owner
        if euid == uid:
            if mode & stat.S_IRUSR:
                return True, None, None
            return False, errno.EACCES, "Permission denied (owner)"

        # group
        if gid == egid or gid in groups:
            if mode & stat.S_IRGRP:
                return True, None, None
            return False, errno.EACCES, "Permission denied (group)"

        # other
        if mode & stat.S_IROTH:
            return True, None, None

        return False, errno.EACCES, "Permission denied (other)"

    def check_required_groups(self):
        """
        Check if the current user can access kfd and dri
        Specifically, only care for EACCES/EPERM

        Returns:
            bool: True if all checked devices are accessible, False if any permission errors found
        """

        # Skip check if running as root.
        if os.geteuid() == 0:
            return True

        paths_to_check = []

        # Only add paths for device types that are flagged for checking
        if os.path.exists("/dev/kfd"):
            paths_to_check.append("/dev/kfd")
            paths_to_check += [p for p in sorted(glob.glob("/dev/dri/renderD*"))]

        if not paths_to_check:
            return True

        denied = []

        for path in paths_to_check:
            # Do not try to open all paths, may cause driver issues.
            # Read access is sufficient to check permissions.
            #
            # Reason: GPUs which support partitioning (memory/compute),
            # logical devices will not be valid until configured.
            # See `sudo amd-smi set -h` or applicable APIs
            # to configure on supported hardware.
            #
            # Example error dmesg output:
            # [965358.883112] amdgpu 0000:15:00.0: amdgpu: renderD153 partition 1 not valid!
            # [965358.883283] amdgpu 0000:15:00.0: amdgpu: renderD154 partition 2 not valid!
            # [965358.883438] amdgpu 0000:15:00.0: amdgpu: renderD155 partition 3 not valid!
            # [965358.883594] amdgpu 0000:15:00.0: amdgpu: renderD156 partition 4 not valid!
            # [965358.883749] amdgpu 0000:15:00.0: amdgpu: renderD157 partition 5 not valid!
            # [965358.883904] amdgpu 0000:15:00.0: amdgpu: renderD158 partition 6 not valid!
            # [965358.884060] amdgpu 0000:15:00.0: amdgpu: renderD159 partition 7 not valid!
            ok, err, msg = self._has_read_access(path)
            if ok:
                continue
            # if permission denied or operation not permitted
            if err in (errno.EACCES, errno.EPERM):
                denied.append((path, err, msg, self._stat_info(path)))

        if denied:
            # Collect unique group info from denied devices
            required_groups = {"kfd": [], "renderD": []}
            device_types = {"kfd": [], "renderD": []}

            for path, err, msg, si in denied:
                if "error" not in si:
                    # Categorize devices and collect unique group info
                    if "/dev/kfd" in path:
                        device_types["kfd"].append(path)
                        required_groups["kfd"].append(si)
                    elif "/dev/dri/renderD" in path:
                        device_types["renderD"].append(path)
                        required_groups["renderD"].append(si)

            # Deduplicate group info by converting to tuple for hashing
            for device_type in required_groups:
                unique_groups = list(
                    dict.fromkeys(tuple(sorted(d.items())) for d in required_groups[device_type])
                )
                required_groups[device_type] = [dict(item) for item in unique_groups]

            lines = []
            lines.append("Permission needed to access required GPU device node(s):")

            # Collect all unique groups for usermod command
            all_groups = set()

            # Show summary of denied devices by type with ownership info
            if device_types["kfd"]:
                lines.append("  • /dev/kfd: Permission denied")
                if len(required_groups["kfd"]) > 1:
                    lines.append("    - Required group(s):")
                else:
                    lines.append("    - Required group:")
                for group_info in required_groups["kfd"]:
                    lines.append(
                        "      - User: {user} (UID={uid}) | Group: {group} (GID={gid})".format(
                            user=group_info["user"],
                            uid=group_info["uid"],
                            group=group_info["group"],
                            gid=group_info["gid"],
                        )
                    )
                    all_groups.add(group_info["group"])

            if device_types["renderD"]:
                lines.append(
                    f"  • /dev/dri/renderD*: {len(device_types['renderD'])} device(s) denied"
                )
                if len(required_groups["renderD"]) > 1:
                    lines.append("    - Required group(s):")
                else:
                    lines.append("    - Required group:")
                for group_info in required_groups["renderD"]:
                    lines.append(
                        "      - User: {user} (UID={uid}) | Group: {group} (GID={gid})".format(
                            user=group_info["user"],
                            uid=group_info["uid"],
                            group=group_info["group"],
                            gid=group_info["gid"],
                        )
                    )
                    all_groups.add(group_info["group"])

            # Generate usermod command with all unique groups
            groups_for_usermod = ",".join(sorted(all_groups))

            lines.extend(
                [
                    "",
                    "To resolve this issue, try the following:",
                    "  • Add your user to the required group(s):",
                    f'      sudo usermod -aG {groups_for_usermod} "$USER"',
                    "  • Log out and log back in for the group changes to take effect",
                    "  • Alternatively, run this command with sudo/admin privileges",
                    "",
                ]
            )
            print("\n".join(lines))
            return False

        return True

    def _severity_as_string(self, error_severity, notify_type, for_filename, source=None):
        if source == "fabric":
            # IFoE reports a link going down as non-fatal uncorrected and a link
            # coming back up as non-fatal corrected; there is no other carrier.
            if error_severity == "non_fatal_uncorrected":
                if for_filename:
                    return "fabric-linkdown"
                return "FABRIC-LINKDOWN"
            if error_severity == "non_fatal_corrected":
                if for_filename:
                    return "fabric-linkup"
                return "FABRIC-LINKUP"
            if error_severity == "fatal":
                if for_filename:
                    return "fabric-fatal"
                return "FABRIC-FATAL"
            if for_filename:
                return "fabric-unknown"
            return "FABRIC-UNKNOWN"

        if error_severity == "non_fatal_uncorrected":
            if for_filename:
                return "uncorrected"
            return "NONFATAL-UNCORRECTED"
        elif error_severity == "non_fatal_corrected":
            if for_filename:
                return "corrected"
            return "NONFATAL-CORRECTED"
        elif error_severity == "fatal":
            if notify_type == "BOOT":
                if for_filename:
                    return "boot"
                return "BOOT"
            if for_filename:
                return "fatal"
            return "FATAL"
        if for_filename:
            return "unknown"
        return "UNKNOWN"

    def display_cper_files_generated(
        self, entries, device_handle, logger: Optional["AMDSMILogger"] = None, device_label=None
    ):
        """Print one human-readable summary line per CPER entry.

        Only invoked when neither ``--folder`` nor JSON output is in effect, so
        no filename column is emitted. Header / warning lines are printed by
        the caller (``RasCommands.ras``).

        Returns:
            list: Always returns ``[]`` (kept for symmetry with
            ``dump_cper_entries``).
        """
        if logger is not None and (logger.is_json_format() or logger.is_csv_format()):
            return []

        for entry in entries.values():
            timestamp = entry.get("timestamp", "unknown")
            type_col = device_label if device_label is not None else "-"
            output = ""
            if not isinstance(device_handle, Path) or device_label is not None:
                if device_label is None:
                    type_col = f"GPU {self.get_gpu_id_from_device_handle(device_handle)}"
                prefix = self._severity_as_string(
                    entry.get("error_severity", "Unknown"),
                    entry.get("notify_type", "Unknown"),
                    False,
                    entry.get("source"),
                )
                output = f"{timestamp:<20} {type_col:<8} {prefix:<20}"

            self.cper_print(output, logger)
        return []

    def cper_print(self, text, logger: Optional["AMDSMILogger"] = None):
        """Write *text* to the logger's file destination or to stdout.

        When *logger* is provided and its destination is a Path (i.e. the
        user passed ``--file``), the text is appended to that file.
        Otherwise it is printed to stdout.
        """
        if logger is not None and isinstance(logger.destination, Path):
            with logger.destination.open("a", encoding="utf-8") as f:
                f.write(text + "\n")
        else:
            print(text)

    def _print_header(self, folder, logger: Optional["AMDSMILogger"] = None):
        """Print the CPER column header line (skipped for JSON output)."""
        if logger is not None and (logger.is_json_format() or logger.is_csv_format()):
            return

        header = f"{'timestamp':<20} {'device':<8} {'severity':<20}"
        if folder:
            header += f" {'file_name':<25} {'list of afids'}"

        self.cper_print(header, logger)

    def _write_cper_files(
        self,
        folder,
        entries,
        cper_data,
        device_handle,
        file_limit=None,
        cper_file=None,
        cper_counter=None,
        device_label=None,
    ):
        """Write each CPER entry to ``<folder>/<prefix>-<n>.cper`` plus a sibling
        ``.json`` metadata file, enforce ``file_limit`` rotation, and collect the
        per-file display data.

        This is the pure file-I/O half of the CPER dump; formatting and emission
        live in ``dump_cper_entries``.

        Returns:
            dict: Ordered mapping of written ``cper_path`` to
            ``[timestamp, gpu_id, severity, cper_name, raw_bytes]``.
        """
        if cper_counter is None:
            cper_counter = [0]
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)

        output_rows = {}
        for entry_index, entry in enumerate(entries.values()):
            # Determine prefix/severity
            error_severity = entry.get("error_severity", "").lower()
            notify_type = entry.get("notify_type", "")
            source = entry.get("source")
            severity_prefix = self._severity_as_string(error_severity, notify_type, True, source)
            # Fabric and GPU already embed device type in their severity prefix.
            # AI-NIC does not (severity is now device-agnostic), so prepend explicitly.
            file_prefix = f"ainic-{severity_prefix}" if source == "ainic" else severity_prefix

            # Generate filenames
            count = cper_counter[0] + 1
            if cper_file:
                cper_name = cper_file
            else:
                cper_name = f"{file_prefix}-{count}.cper"
            json_name = f"{file_prefix}-{count}.json"
            cper_path = folder / cper_name
            json_path = folder / json_name

            # Write CPER binary file
            try:
                self.write_binary(
                    cper_data[entry_index]["bytes"], cper_data[entry_index]["size"], cper_path
                )
            except Exception as e:
                logging.debug(f"Failed to write CPER file {cper_path}: {e}")

            # Write JSON metadata file
            try:
                with json_path.open("w") as cper_json_file:
                    json.dump(
                        obj=entry,
                        fp=cper_json_file,
                        indent=2,
                        default=lambda o: (
                            o.rstrip(b"\x00").decode("ascii")
                            if isinstance(o, bytes)
                            and all(0x20 <= b < 0x7F for b in o.rstrip(b"\x00"))
                            else o.hex()
                            if isinstance(o, bytes)
                            else str(o)
                        ),
                    )
            except Exception as e:
                logging.debug(f"Failed to write JSON file {json_path}: {e}")

            # Collect data for printing. Carry the in-memory bytes alongside
            # the path so the AFID decode loop does not have to read
            # the file we just wrote back from disk.
            timestamp = entry.get("timestamp", "unknown")
            if device_label is not None:
                type_col = device_label
            elif not isinstance(device_handle, Path):
                type_col = f"GPU {self.get_gpu_id_from_device_handle(device_handle)}"
            else:
                type_col = "-"
            severity = self._severity_as_string(error_severity, notify_type, False, source)
            output_rows[cper_path] = [
                timestamp,
                type_col,
                severity,
                cper_name,
                cper_data[entry_index]["bytes"],
            ]
            cper_counter[0] += 1

        # Batch deletion if file limit is exceeded (AFTER writing ALL new files)
        if file_limit:
            folder_files = list(sorted(folder.glob("*.cper"), key=lambda p: p.stat().st_mtime))
            if len(folder_files) > file_limit:
                files_to_delete = len(folder_files) - file_limit
                for old_file in folder_files[:files_to_delete]:
                    try:
                        old_file.unlink()
                        json_file = old_file.with_suffix(".json")
                        if json_file.exists():
                            json_file.unlink()
                    except OSError as e:
                        logging.debug(f"Failed to delete file {old_file}: {e}")
        return output_rows

    def dump_cper_entries(
        self,
        folder,
        entries,
        cper_data,
        device_handle,
        file_limit=None,
        cper_file=None,
        logger: Optional["AMDSMILogger"] = None,
        emit_inline=True,
        cper_counter=None,
        device_label=None,
    ):
        """
        Dump CPER entries to files in the specified folder. Handles batch deletion if file limit is exceeded.

        Parameters:
        folder (str): Path to the folder where CPER files will be dumped.
        entries (dict): Dictionary containing CPER entry metadata.
        cper_data (list): List of CPER data objects with 'bytes' and 'size' keys.
        device_handle: Device handle for GPU identification.
        file_limit (int, optional): Maximum number of files to retain in the folder.
        cper_file (str, optional): Override filename for the CPER binary file.
        logger (AMDSMILogger, optional): Logger for format detection and output routing.
        emit_inline (bool): If True, emit output inline here; if False, suppress
            inline emission so the caller can batch the returned rows (default True).
        cper_counter (list[int], optional): Single-element mutable counter shared
            across calls within one ``ras`` invocation so generated filenames
            are 1-indexed and monotonically increasing across GPUs/iterations.
            Defaults to a fresh ``[0]`` if omitted.

        Returns:
            list: JSON row dicts when JSON format is active, otherwise ``[]``.
        """
        json_output = logger is not None and (logger.is_json_format() or logger.is_csv_format())
        # Only the AFID message text varies by format. json_output picks the branch.
        output_format = logger.format if logger is not None else "human"
        if cper_counter is None:
            cper_counter = [0]

        if folder:
            output_rows = self._write_cper_files(
                folder,
                entries,
                cper_data,
                device_handle,
                file_limit=file_limit,
                cper_file=cper_file,
                cper_counter=cper_counter,
                device_label=device_label,
            )

            # Print collected rows
            if json_output:
                json_rows = []
                for cper_path, row in output_rows.items():
                    timestamp, gpu_id, severity, fname, raw_bytes = row
                    cper_path_str = str(cper_path)
                    json_path_str = str(Path(cper_path).with_suffix(".json"))
                    try:
                        # Convert list of integers to bytes if necessary
                        if isinstance(raw_bytes, list):
                            # Handle signed bytes (convert negative values to unsigned)
                            raw_bytes = bytes(x & 0xFF for x in raw_bytes)
                        afid_record = self.build_afid_record(
                            cper_path, output_format, afids=self.cper_dump_afids(raw_bytes)
                        )
                    except amdsmi_exception.AmdSmiLibraryException as e:
                        logging.debug(f"Failed to fetch AFIDs for {cper_path}: {e}")
                        # Records the status so the decode failure reaches the exit
                        # code. NO_PERM aborts instead, since it is not per-file.
                        self.record_or_raise(e)
                        afid_record = self.build_afid_record(
                            cper_path, output_format, code=e.get_error_code()
                        )
                    json_rows.append(
                        {
                            "timestamp": timestamp,
                            "device": gpu_id,
                            "severity": severity,
                            "cper_file": cper_path_str,
                            "metadata_file": json_path_str,
                            "afids": afid_record["afids"],
                            "decode_failed": afid_record["decode_failed"],
                            "status": afid_record["status"],
                            "message": afid_record["message"],
                            "code": afid_record["code"],
                        }
                    )
                if logger is not None and logger.is_csv_format():
                    json_rows = [{**r, "afids": self.afid_cell(r)} for r in json_rows]
                if emit_inline:
                    self.cper_print(json.dumps(json_rows, indent=2), logger)
                return json_rows
            else:
                for cper_path, row in output_rows.items():
                    timestamp, gpu_id, severity, fname, raw_bytes = row
                    try:
                        # Convert list of integers to bytes if necessary
                        if isinstance(raw_bytes, list):
                            # Handle signed bytes (convert negative values to unsigned)
                            raw_bytes = bytes(x & 0xFF for x in raw_bytes)
                        afid_record = self.build_afid_record(
                            cper_path, output_format, afids=self.cper_dump_afids(raw_bytes)
                        )
                    except amdsmi_exception.AmdSmiLibraryException as e:
                        logging.debug(f"Failed to fetch AFIDs for {cper_path}: {e}")
                        # Records the status so the decode failure reaches the exit
                        # code. NO_PERM aborts instead, since it is not per-file.
                        self.record_or_raise(e)
                        afid_record = self.build_afid_record(
                            cper_path, output_format, code=e.get_error_code()
                        )
                    afids_str = self.afid_cell(afid_record)
                    self.cper_print(
                        f"{timestamp:<20} {gpu_id:<8} {severity:<20} {fname:<25} {afids_str}",
                        logger,
                    )
        else:
            if json_output:
                try:
                    if device_label is not None:
                        type_col = device_label
                    else:
                        type_col = f"GPU {self.get_gpu_id_from_device_handle(device_handle)}"
                    json_rows = []
                    for entry in entries.values():
                        severity = self._severity_as_string(
                            entry.get("error_severity", "Unknown"),
                            entry.get("notify_type", "Unknown"),
                            False,
                            entry.get("source"),
                        )
                        json_rows.append(
                            {
                                "timestamp": entry.get("timestamp", "unknown"),
                                "device": type_col,
                                "severity": severity,
                            }
                        )
                    if emit_inline:
                        self.cper_print(json.dumps(json_rows, indent=2), logger)
                    return json_rows
                except Exception as e:
                    logging.debug(f"Failed to build json summary rows: {e}")
            else:
                # Print entries as JSON if no folder is specified
                try:
                    self.cper_print(
                        json.dumps(
                            entries,
                            indent=2,
                            default=lambda o: (
                                o.rstrip(b"\x00").decode("ascii")
                                if isinstance(o, bytes)
                                and all(0x20 <= b < 0x7F for b in o.rstrip(b"\x00"))
                                else o.hex()
                                if isinstance(o, bytes)
                                else str(o)
                            ),
                        ),
                        logger,
                    )
                except Exception as e:
                    logging.debug(f"Failed to dump entries as JSON: {e}")
        return []

    def write_binary(self, data, size, filepath):
        """
        Writes binary data directly to a file.

        Parameters:
        data: Either a bytes object or a list of integers representing binary data.
        size (int): The number of bytes to write.
        filepath: The path to the output file.
        """
        with open(filepath, "wb") as f:
            if isinstance(data, list):
                try:
                    # Attempt to convert the list to a bytes object.
                    data_bytes = bytes(data[:size])
                except ValueError:
                    # If any value is out of range, force them into 0-255.
                    data_bytes = bytes(x % 256 for x in data[:size])
            else:
                data_bytes = data[:size]
            f.write(data_bytes)

    def cper_dump_afids(self, cper_file: Union[bytes, Path]):
        # Normalize the input to raw bytes. Callers pass either the in-memory
        # CPER bytes (the --cper write path and the --afid --folder read path,
        # which reads with O_NOFOLLOW) or a Path to a .cper file (the
        # --afid --cper-file read path).
        if isinstance(cper_file, Path):
            raw = cper_file.read_bytes()
        else:
            raw = cper_file
        # A decode failure raises AmdSmiLibraryException carrying the real
        # AMDSMI_STATUS_*; callers catch it (or let it reach the top-level
        # handler) to surface a truthful exit code. No translation here.
        afids, num_afids = amdsmi_interface.amdsmi_get_afids_from_cper(raw)
        return afids

    def get_partition_id(self, device_handle, gpu_id=None) -> int:
        partition_id = -1
        try:
            kfd_info = amdsmi_interface.amdsmi_get_gpu_kfd_info(device_handle)
            partition_id = kfd_info["current_partition_id"]
        except amdsmi_exception.AmdSmiLibraryException as e:
            logging.debug("Failed to get kfd info for gpu %s | %s", gpu_id, e.get_error_info())
        return partition_id

    def get_primary_partition_gpu_id(self, device_handle) -> Union[int, None]:
        try:
            bdf = amdsmi_interface.amdsmi_get_gpu_device_bdf(device_handle)
            if bdf is None:
                logging.debug("Failed to get device BDF: BDF is None")
                return None
            # Construct primary partition BDF (base + ".0" for function 0)
            primary_bdf = bdf[:10] + ".0"
            try:
                primary_device_handle = amdsmi_interface.amdsmi_get_processor_handle_from_bdf(
                    primary_bdf
                )
                partition_id = self.get_partition_id(primary_device_handle)
                if partition_id == 0:
                    return self.get_gpu_id_from_device_handle(primary_device_handle)
                return None
            except amdsmi_exception.AmdSmiLibraryException as e:
                logging.debug(
                    "Failed to get primary partition device handle with BDF %s: %s",
                    primary_bdf,
                    e.get_error_info(),
                )
                return None
        except amdsmi_exception.AmdSmiLibraryException as e:
            logging.debug("Failed to get partition device BDF: %s", e.get_error_info())
            return None

    def is_primary_partition(self, device_handle, gpu_id=None) -> bool:
        partition_id = self.get_partition_id(device_handle, gpu_id)
        if partition_id != 0:
            logging.debug(f"Skipping gpu {gpu_id} on non zero partition {partition_id}")
            return False
        return True

    def _emit_cper_output(
        self,
        entries,
        cper_data,
        device_handle,
        args,
        logger: "AMDSMILogger",
        collected_json_rows,
        emit_inline,
        cper_counter,
        device_label=None,
    ):
        """Dispatch CPER output to the appropriate handler.

        When ``--folder`` is specified or JSON format is active, writes CPER files
        and/or emits structured JSON via dump_cper_entries().
        Otherwise, prints a human-readable summary via display_cper_files_generated().

        Note:
            *collected_json_rows* is mutated in place (extended with new rows).
        """
        if args.folder or logger.is_json_format():
            cper_rows = self.dump_cper_entries(
                args.folder,
                entries,
                cper_data,
                device_handle,
                args.file_limit,
                logger=logger,
                emit_inline=emit_inline,
                cper_counter=cper_counter,
                device_label=device_label,
            )
            collected_json_rows.extend(cper_rows)
        else:
            self.display_cper_files_generated(
                entries, device_handle, logger=logger, device_label=device_label
            )

    def ras_cper(self, args, device_handle, logger, gpu_idx, emit_inline=True, cper_counter=None):
        """Fetch and process CPER entries for a single GPU.

        Handles:
        - Parsing severity mask from args.severity
        - Fetching CPER entries from the kernel driver in a loop
        - Dispatching output via _emit_cper_output()

        Args:
            args: Parsed CLI arguments (severity, folder, file_limit, follow, cursor, etc.)
            device_handle: GPU device handle
            logger: AMDSMILogger instance for format detection and output routing
            gpu_idx: Index into args.cursor for this GPU
            emit_inline: Whether to emit output inline here vs. return rows for
                the caller to batch (default True)
            cper_counter: Single-element mutable counter shared across GPUs/iterations.
                Defaults to a fresh ``[0]`` if omitted.

        Returns:
            list: Collected JSON rows (empty list if not JSON format)

        Side effects:
            ``args.cursor[gpu_idx]`` is updated with the new cursor position.
        """
        severity_mask = self._parse_cper_severity_mask(args.severity)
        buffer_size = 1048576
        if cper_counter is None:
            cper_counter = [0]

        gpu_id = self.get_gpu_id_from_device_handle(device_handle)
        gpu_label = f"GPU {gpu_id}"

        primary_partition = self.is_primary_partition(device_handle, gpu_id)
        if not primary_partition:
            return []

        logger.set_cper_exit_message(False)

        num_entries = 0
        collected_json_rows = []
        entries = {}
        cper_data = []
        gpu_cper_unavailable = False
        gpu_cper_error_code = None

        while True:
            try:
                entries, new_cursor, cper_data, _status_code = (
                    amdsmi_interface.amdsmi_get_gpu_cper_entries(
                        device_handle, severity_mask, buffer_size, args.cursor[gpu_idx]
                    )
                )
                logging.debug(f"cper_entries | entries: {entries}")
                num_entries = num_entries + len(entries)
            except amdsmi_exception.AmdSmiLibraryException as e:
                if e.get_error_code() == amdsmi_interface.amdsmi_wrapper.AMDSMI_STATUS_NO_PERM:
                    raise PermissionError(
                        "Error opening CPER file. This command requires elevation"
                    ) from e
                if (
                    e.get_error_code()
                    == amdsmi_interface.amdsmi_wrapper.AMDSMI_STATUS_NOT_SUPPORTED
                    or e.get_error_code()
                    == amdsmi_interface.amdsmi_wrapper.AMDSMI_STATUS_FILE_NOT_FOUND
                ):
                    # GPU CPER unavailable; try fabric before raising
                    gpu_cper_unavailable = True
                    gpu_cper_error_code = e.get_error_code()
                    logging.debug(f"GPU CPER unavailable: {e}")
                    break
                if e.get_error_code() == amdsmi_interface.amdsmi_wrapper.AMDSMI_STATUS_FILE_ERROR:
                    raise amdsmi_cli_exceptions.AmdSmiLibraryErrorException(
                        logger.format,
                        e.get_error_code(),
                        detail="Error opening CPER file. Unable to read CPER File",
                    ) from e
                else:
                    logging.debug(f"Cannot retrieve CPER entries: {e}")
                    break

            args.cursor[gpu_idx] = new_cursor
            if len(entries) == 0:
                break

            self._emit_cper_output(
                entries,
                cper_data,
                device_handle,
                args,
                logger,
                collected_json_rows,
                emit_inline,
                cper_counter,
                device_label=gpu_label,
            )

        # Fetch fabric CPER entries (IFoE RAS events). Fabric cursors live in a
        # separate list so --follow does not interleave them with the GPU cursors.
        fabric_cursors = getattr(args, "fabric_cursor", None)
        if fabric_cursors is None:
            fabric_cursors = []
            args.fabric_cursor = fabric_cursors
        while len(fabric_cursors) <= gpu_idx:
            fabric_cursors.append(0)

        fabric_has_more = False
        while True:
            prev_fabric_cursor = fabric_cursors[gpu_idx]
            try:
                fabric_entries, new_fabric_cursor, fabric_cper_data, fabric_status_code = (
                    amdsmi_interface.amdsmi_get_fabric_cper_entries(
                        device_handle, severity_mask, buffer_size, fabric_cursors[gpu_idx]
                    )
                )
                logging.debug(
                    f"fabric_cper_entries | entries: {fabric_entries}, status: {fabric_status_code}"
                )
                num_entries = num_entries + len(fabric_entries)

                # Check if the status indicates more data is available or if we're done
                fabric_has_more = (
                    fabric_status_code == amdsmi_interface.amdsmi_wrapper.AMDSMI_STATUS_MORE_DATA
                )
            except amdsmi_exception.AmdSmiLibraryException as e:
                if e.get_error_code() == amdsmi_interface.amdsmi_wrapper.AMDSMI_STATUS_NO_PERM:
                    raise PermissionError(
                        "Error accessing fabric CPER. This command requires elevation"
                    ) from e
                if (
                    e.get_error_code()
                    == amdsmi_interface.amdsmi_wrapper.AMDSMI_STATUS_NOT_SUPPORTED
                ):
                    logging.debug("Fabric CPER not supported on this device")
                    break
                if (
                    e.get_error_code()
                    == amdsmi_interface.amdsmi_wrapper.AMDSMI_STATUS_OUT_OF_RESOURCES
                ):
                    raise amdsmi_cli_exceptions.AmdSmiLibraryErrorException(
                        logger.format,
                        e.get_error_code(),
                        detail="Fabric CPER entries exceed internal buffer capacity",
                    ) from e
                logging.debug(f"Cannot retrieve fabric CPER entries: {e}")
                break

            # Only update cursor if we got entries or if the library advanced it (non-zero).
            # When cursor returns 0 with no entries, it means "end of current data" —
            # preserve the last valid cursor so --follow doesn't restart from 0.
            if len(fabric_entries) > 0 or new_fabric_cursor != 0:
                fabric_cursors[gpu_idx] = new_fabric_cursor

            # Emit output if we have entries
            if len(fabric_entries) > 0:
                self._emit_cper_output(
                    fabric_entries,
                    fabric_cper_data,
                    device_handle,
                    args,
                    logger,
                    collected_json_rows,
                    emit_inline,
                    cper_counter,
                    device_label="Fabric",
                )

            if not fabric_has_more:
                break

            if len(fabric_entries) == 0 and fabric_cursors[gpu_idx] == prev_fabric_cursor:
                break

        if gpu_cper_unavailable and num_entries == 0 and not args.follow:
            raise amdsmi_cli_exceptions.AmdSmiLibraryErrorException(
                logger.format,
                gpu_cper_error_code,
                detail="Error accessing CPER files. This command requires CPER to be enabled.",
            )

        if num_entries == 0 and not args.follow:
            # If nothing was found, still emit the warning/header logic.
            self._emit_cper_output(
                entries,
                cper_data,
                device_handle,
                args,
                logger,
                collected_json_rows,
                emit_inline,
                cper_counter,
                device_label=gpu_label,
            )
        return collected_json_rows

    def ras_cper_ainic(
        self, args, ainic_handle, logger, ainic_idx, emit_inline=True, cper_counter=None
    ):
        """Fetch and process CPER entries for a single AI-NIC device.

        Reads /sys/kernel/debug/pds_core/<bdf>/cper_events via the existing
        GPU CPER file reader (same UEFI binary format). The cursor tracks
        position across --follow iterations with the same semantics as GPU CPER.

        Args:
            args: Parsed CLI arguments (severity, folder, file_limit, follow, etc.)
            ainic_handle: AI-NIC processor handle
            logger: AMDSMILogger instance
            ainic_idx: Index into args.ainic_cursor for this device
            emit_inline: Whether to emit output inline vs. return rows for batching
            cper_counter: Shared 1-indexed filename counter across all devices

        Returns:
            list: Collected JSON rows (empty list if not JSON format)

        Side effects:
            ``args.ainic_cursor[ainic_idx]`` is updated with the new cursor position.
        """
        severity_mask = self._parse_cper_severity_mask(args.severity)
        buffer_size = 1048576
        if cper_counter is None:
            cper_counter = [0]

        ainic_cursors = getattr(args, "ainic_cursor", None)
        if ainic_cursors is None:
            ainic_cursors = []
            args.ainic_cursor = ainic_cursors
        while len(ainic_cursors) <= ainic_idx:
            ainic_cursors.append(0)

        collected_json_rows = []
        entries = {}
        cper_data = []
        num_entries = 0

        while True:
            try:
                entries, new_cursor, cper_data, _status = (
                    amdsmi_interface.amdsmi_get_nic_cper_entries(
                        ainic_handle, severity_mask, buffer_size, ainic_cursors[ainic_idx]
                    )
                )
                logging.debug("ainic_cper_entries | entries: %s", entries)
                num_entries += len(entries)
            except amdsmi_exception.AmdSmiLibraryException as e:
                if e.get_error_code() == amdsmi_interface.amdsmi_wrapper.AMDSMI_STATUS_NO_PERM:
                    raise PermissionError(
                        "Error accessing AI-NIC CPER. This command requires elevation"
                    ) from e
                if e.get_error_code() in (
                    amdsmi_interface.amdsmi_wrapper.AMDSMI_STATUS_NOT_SUPPORTED,
                    amdsmi_interface.amdsmi_wrapper.AMDSMI_STATUS_FILE_NOT_FOUND,
                    amdsmi_interface.amdsmi_wrapper.AMDSMI_STATUS_FILE_ERROR,
                ):
                    logging.debug("AI-NIC CPER not available for this device: %s", e)
                    return []
                logging.debug("Cannot retrieve AI-NIC CPER entries: %s", e)
                break

            ainic_cursors[ainic_idx] = new_cursor
            if len(entries) == 0:
                break

            self._emit_cper_output(
                entries,
                cper_data,
                ainic_handle,
                args,
                logger,
                collected_json_rows,
                emit_inline,
                cper_counter,
                device_label=f"NIC {ainic_idx}",
            )

        if num_entries == 0 and not args.follow:
            self._emit_cper_output(
                entries,
                cper_data,
                ainic_handle,
                args,
                logger,
                collected_json_rows,
                emit_inline,
                cper_counter,
                device_label=f"NIC {ainic_idx}",
            )

        return collected_json_rows

    @staticmethod
    def _parse_cper_severity_mask(severity_list):
        """Convert a list of severity strings into a bitmask.

        Supported values: ``"all"``, ``"fatal"``, ``"nonfatal"`` /
        ``"nonfatal-uncorrected"``, ``"corrected"`` / ``"nonfatal-corrected"``.

        Args:
            severity_list: List of severity strings from --severity arg

        Returns:
            int: Bitmask for CPER severity filtering
        """
        severity_mask = 0
        for sev in set(severity_list):
            if sev == "all":
                severity_mask |= (1 << 0) | (1 << 1) | (1 << 2)
            elif sev == "fatal":
                severity_mask |= 1 << 1
            elif sev in ("nonfatal", "nonfatal-uncorrected"):
                severity_mask |= 1 << 0
            elif sev in ("nonfatal-corrected", "corrected"):
                severity_mask |= 1 << 2
        return severity_mask

    def get_bitmask_ranges(self, bitmask_dict):
        ranges = {}
        # start index of the first bitmask
        current_start = 0

        for cpu, bitmask in bitmask_dict.items():
            # Convert the bitmask to a binary string
            binary_str = bin(int(bitmask, 16))[2:].zfill(64)

            binary_str = binary_str[::-1]
            start = 0
            end = len(binary_str) - 1
            # Find the range of set bits
            start_b = binary_str.find("1")
            end_b = binary_str.rfind("1")

            start_setbit = start_b + current_start
            end_setbit = end_b + current_start

            # Calculate the actual bit positions
            end_bit = current_start + end

            # Update the start index for the next bitmask
            current_start = end_bit + 1

            # Store the range in the dictionary
            if start_b == -1 and end_b == -1:
                ranges[cpu] = "N/A"
            else:
                ranges[cpu] = f"{start_setbit}-{end_setbit}"

        return ranges

    def build_xcp_dict(self, key, violation_status, num_partition):
        if not isinstance(violation_status[key], list):
            if "active_" in key:
                if violation_status[key] != "N/A":
                    if violation_status[key] is True:
                        violation_status[key] = "ACTIVE"
                    elif violation_status[key] is False:
                        violation_status[key] = "NOT ACTIVE"
            ret = violation_status[key]
        elif isinstance(violation_status[key], list):
            for row in violation_status[key]:
                for element in row:
                    if element != "N/A":
                        if "active_" in key:
                            if element is True:
                                row[row.index(element)] = "ACTIVE"
                            elif element is False:
                                row[row.index(element)] = "NOT ACTIVE"
                        elif ("per_" in key) or ("acc_" in key):
                            row[row.index(element)] = element
                    else:
                        continue
            ret = {f"xcp_{i}": violation_status[key][i] for i in range(num_partition)}
        return ret

    @lru_cache(maxsize=1)
    def _get_socket_counts(self):
        """Discover and cache basic topology counts for sockets.

        This helper queries AMDSMI for all socket handles and categorizes them:
            - total_sockets: total number of sockets (CPU + GPU) reported
            - gpu_sockets: number of GPU sockets (identified by BDF-style strings, e.g. '0000:08:00')
            - cpu_sockets: number of CPU sockets (non-BDF style, e.g. '0', '1', ...)

        The result is cached (LRU maxsize=1). If system topology changes
        (e.g. GPUs added/removed), callers must explicitly clear the cache
        via `self._get_socket_counts.cache_clear()`.

        Returns:
            tuple[int, int, int]:
                (total_sockets, gpu_sockets, cpu_sockets)
        """
        gpu_sockets = 0
        cpu_sockets = 0

        try:
            sockets = amdsmi_interface.amdsmi_get_socket_handles()
            for socket in sockets:
                try:
                    info = str(amdsmi_interface.amdsmi_get_socket_info(socket))
                    logging.debug(f"Socket info: {info}")
                    # Check if it contains BDF format: 0000:08:00 -> GPU socket
                    # CPU socket: 0, 1, etc. (does not contain ':')
                    if info.count(":") == 2:
                        gpu_sockets += 1
                    else:
                        cpu_sockets += 1
                except amdsmi_exception.AmdSmiLibraryException as e:
                    logging.debug(f"Failed to get socket info: {e}")
        except amdsmi_exception.AmdSmiLibraryException as e:
            logging.debug(f"Failed to get socket handles: {e}")
            sockets = []

        return (len(sockets), gpu_sockets, cpu_sockets)

    @staticmethod
    def average_flattened_ints(data, context="data"):
        """Calculate the average of flattened integers from a list or tuple
        Args:
            data (list or tuple): Data to calculate the average from
            context (str, optional): Context for logging. Defaults to "data".
        Returns:
            float or str: Average of integers if available, otherwise "N/A"
        """
        # Type validation - ensure data is list or tuple
        # Note: Data can be nested list of lists and will filter out N/A values
        if not isinstance(data, (list, tuple)):
            logging.debug(f"Invalid data type for {context}: expected list/tuple, got {type(data)}")
            return "N/A"

        # Flatten nested lists and filter integers
        flat = [
            v
            for value in data
            for v in (value if isinstance(value, list) else [value])
            if isinstance(v, int)
        ]
        return round(sum(flat) / len(flat)) if flat else "N/A"

    def _get_metric_version_and_partition_info(
        self, gpu_metrics_info, is_partition_metrics, gpu_id, gpu_handle
    ):
        """
        Helper method to compute metric version, partition ID, and num_partition for dynamic metrics.
        Handles logging updates internally for reusability.

        Args:
            gpu_metrics_info (dict): GPU metrics info from amdsmi_get_gpu_metrics_info.
            is_partition_metrics (bool): Whether this is for partition metrics.
            gpu_id (int): GPU ID for logging.
            gpu_handle: GPU device handle for KFD info retrieval.

        Returns:
            dict: {
                'metric_version': float or "N/A",
                'partition_id': int or "N/A",
                'num_partition': int or "N/A",
                'num_xcp': int or "N/A"  # Alias for num_partition
            }
        """
        # Compute metric version from header revisions
        metric_version = "N/A"
        format_rev = gpu_metrics_info.get("common_header.format_revision", "N/A")
        content_rev = gpu_metrics_info.get("common_header.content_revision", "N/A")
        if format_rev != "N/A" and content_rev != "N/A":
            try:
                metric_version = float(f"{format_rev}.{content_rev}")
            except ValueError:
                metric_version = "N/A"  # Fallback if conversion fails

        # Retrieve partition ID from KFD info
        partition_id = "N/A"
        try:
            kfd_info = amdsmi_interface.amdsmi_get_gpu_kfd_info(gpu_handle)
            partition_id = kfd_info.get("current_partition_id", "N/A")
        except amdsmi_exception.AmdSmiLibraryException as e:
            logging.debug(
                "Failed to get current partition ID for GPU %s | %s", gpu_id, e.get_error_info()
            )

        # Determine num_partition with fallback logic for dynamic metrics
        num_partition = gpu_metrics_info.get("num_partition", "N/A")
        if metric_version != "N/A" and num_partition == "N/A":
            # Workaround: Default to 1 for newer metric versions if num_partition is missing
            # (Confirmed with driver team; applies to GPU and partition metrics)
            if not is_partition_metrics and metric_version >= 1.9:
                num_partition = 1
            elif is_partition_metrics and metric_version >= 1.1:
                num_partition = 1
            elif partition_id != "N/A" and partition_id > 0:
                # Fallback to partition_id if partitions exist but num_partition is unavailable
                num_partition = partition_id
            # Else: Remains "N/A" if no conditions match

        # Alias num_xcp for XCP metrics usage
        num_xcp = num_partition

        # Debug logging
        logging.debug(
            "GPU %s | Metric version: %s, num_partition: %s, partition_id: %s, num_xcp: %s",
            gpu_id,
            metric_version,
            num_partition,
            partition_id,
            num_xcp,
        )

        return {
            "metric_version": metric_version,
            "partition_id": partition_id,
            "num_partition": num_partition,
            "num_xcp": num_xcp,
        }

    def is_split_compute_partition(self, device_handle, partition_id=None):
        """Whether ``device_handle`` is a compute partition of a GPU in a mode other than SPX.

        The rule amdsmi_get_gpu_activity() follows to report a partition's own GFX activity:
        the compute partition mode reads as anything but SPX, or is there but cannot be read;
        without a mode (only a GPU's first partition has one), the partition ID is not 0.
        ``partition_id`` is amdsmi_get_gpu_kfd_info()'s current_partition_id, read here if
        needed and not given.
        """
        try:
            # The deprecated getter reads only the mode, as the library does;
            # amdsmi_get_gpu_accelerator_partition_profile() also rereads gpu_metrics.
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", DeprecationWarning)
                return amdsmi_interface.amdsmi_get_gpu_compute_partition(device_handle) != "SPX"
        except amdsmi_exception.AmdSmiLibraryException as e:
            # Whether the GPU is split is not known: the library's GFX activity is N/A.
            if e.get_error_code() != amdsmi_interface.amdsmi_wrapper.AMDSMI_STATUS_NOT_SUPPORTED:
                return True
        if partition_id is None:
            try:
                kfd_info = amdsmi_interface.amdsmi_get_gpu_kfd_info(device_handle)
            except amdsmi_exception.AmdSmiLibraryException:
                return False
            partition_id = kfd_info["current_partition_id"]
        return partition_id not in (0, "N/A")

    def get_gpu_board_temperatures(self, device_handle, gpu_id, logger):
        """Get GPU board temperature readings

        Args:
            device_handle: GPU device handle
            gpu_id: GPU identifier for logging
            logger: AMDSMILogger instance

        Returns:
            dict: GPU board temperature data or empty dict if all values are N/A
        """
        gpu_board_temp_dict = {}

        for temp_type in gpu_board_temp_types():
            type_name = temp_type.name.replace("GPUBOARD_", "")
            try:
                gpu_board_temp_holder = amdsmi_interface.amdsmi_get_temp_metric(
                    device_handle, temp_type, amdsmi_interface.AmdSmiTemperatureMetric.CURRENT
                )
                if gpu_board_temp_holder != "N/A":
                    gpu_board_temp_dict[f"{type_name}"] = self.unit_format(
                        logger, gpu_board_temp_holder, "\N{DEGREE SIGN}C"
                    )
                else:
                    gpu_board_temp_dict[f"{type_name}"] = "N/A"
            except amdsmi_exception.AmdSmiLibraryException as e:
                gpu_board_temp_dict[f"{type_name}"] = "N/A"
                logging.debug(
                    "Failed to get gpu_board %s for gpu %s | %s",
                    type_name,
                    gpu_id,
                    e.get_error_info(),
                )

        return gpu_board_temp_dict

    def get_base_board_temperatures(self, device_handle, gpu_id, logger):
        """Get base board temperature readings

        Args:
            device_handle: GPU device handle
            gpu_id: GPU identifier for logging
            logger: AMDSMILogger instance

        Returns:
            dict: Base board temperature data or empty dict if all values are N/A
        """
        base_board_temp_dict = {}

        # Newer ASICs mark the baseboard telemetry owner via pm_dev_attr; skip
        # devices that don't own it. Older ASICs (no pm_dev_attr) probe as before.
        pm_dev_attr = self.get_pm_dev_attr(device_handle)
        if pm_dev_attr is not None and not pm_dev_attr & self.PM_DEV_ATTR_SYS_METRICS_MANAGER:
            return {
                temp_type.name.replace("BASEBOARD_", ""): "N/A"
                for temp_type in base_board_temp_types()
            }

        for temp_type in base_board_temp_types():
            type_name = temp_type.name.replace("BASEBOARD_", "")
            try:
                base_board_temp_holder = amdsmi_interface.amdsmi_get_temp_metric(
                    device_handle, temp_type, amdsmi_interface.AmdSmiTemperatureMetric.CURRENT
                )
                if base_board_temp_holder != "N/A":
                    base_board_temp_dict[f"{type_name}"] = self.unit_format(
                        logger, base_board_temp_holder, "\N{DEGREE SIGN}C"
                    )
                else:
                    base_board_temp_dict[f"{type_name}"] = "N/A"
            except amdsmi_exception.AmdSmiLibraryException as e:
                base_board_temp_dict[f"{type_name}"] = "N/A"
                logging.debug(
                    "Failed to get base_board %s for gpu %s | %s",
                    type_name,
                    gpu_id,
                    e.get_error_info(),
                )

        return base_board_temp_dict

    def validate_and_set_power_cap(
        self, device_handle, power_type, power_type_key, requested_power_cap, logger
    ):
        """Validate and set power cap for a specific sensor.

        Args:
            device_handle: GPU device handle
            power_type: Sensor ID (0 for ppt0, 1 for ppt1)
            power_type_key: Display name for the sensor (e.g., "PPT0")
            requested_power_cap: Requested power cap value in watts
            logger: AMDSMILogger instance for format-aware output

        Returns:
            dict or str: Structured data for JSON/CSV or formatted string for human-readable output
        """
        try:
            power_cap_info = amdsmi_interface.amdsmi_get_power_cap_info(device_handle, power_type)
            gpu_id = self.get_gpu_id_from_device_handle(device_handle)
            logging.debug(f"Power cap info for gpu {gpu_id} {power_type_key} | {power_cap_info}")

            min_power_cap = self.convert_SI_unit(
                power_cap_info["min_power_cap"], AMDSMIHelpers.SI_Unit.MICRO
            )
            max_power_cap = self.convert_SI_unit(
                power_cap_info["max_power_cap"], AMDSMIHelpers.SI_Unit.MICRO
            )
            current_power_cap = self.convert_SI_unit(
                power_cap_info["power_cap"], AMDSMIHelpers.SI_Unit.MICRO
            )
            if "N/A" in (min_power_cap, max_power_cap, current_power_cap):
                raise amdsmi_exception.AmdSmiLibraryException(
                    amdsmi_interface.amdsmi_wrapper.AMDSMI_STATUS_NOT_SUPPORTED
                )
            # Setting power cap to 0 reads back the current cap, so the technical minimum is 1
            min_power_cap = max(min_power_cap, 1)

            # Return structured data for JSON/CSV or formatted string for human-readable
            if requested_power_cap == current_power_cap:
                if logger.is_json_format() or logger.is_csv_format():
                    return {
                        "status": "already_set",
                        "sensor": power_type_key,
                        "requested_power_cap": self.unit_format(logger, requested_power_cap, "W"),
                        "current_power_cap": self.unit_format(logger, current_power_cap, "W"),
                        "message": f"{power_type_key} power cap is already set to {requested_power_cap}W",
                    }
                return f"{power_type_key} power cap is already set to {requested_power_cap}W"
            elif current_power_cap == 0:
                self.error_collector.record(
                    int(amdsmi_cli_exceptions.AmdSmiExitCode.INVALID_PARAMETER_VALUE)
                )
                if logger.is_json_format() or logger.is_csv_format():
                    return {
                        "status": "error",
                        "sensor": power_type_key,
                        "requested_power_cap": self.unit_format(logger, requested_power_cap, "W"),
                        "current_power_cap": self.unit_format(logger, current_power_cap, "W"),
                        "message": f"Unable to set {power_type_key} power cap to {requested_power_cap}W, current value is {current_power_cap}W",
                    }
                return f"Unable to set {power_type_key} power cap to {requested_power_cap}W, current value is {current_power_cap}W"
            elif not min_power_cap <= requested_power_cap <= max_power_cap:
                # Record this device's out-of-range failure and keep going:
                # another device may have a different valid range (e.g. a higher
                # max), so it could still succeed. Raising here would abort the
                # whole loop before the other GPUs are tried (record-then-finalize).
                self.error_collector.record(
                    int(amdsmi_cli_exceptions.AmdSmiExitCode.INVALID_PARAMETER_VALUE)
                )
                message = (
                    f"Unable to set {power_type_key} power cap to {requested_power_cap}W. "
                    f"Power cap must be between {min_power_cap}W and {max_power_cap}W"
                )
                if logger.is_json_format() or logger.is_csv_format():
                    return {
                        "status": "error",
                        "sensor": power_type_key,
                        "requested_power_cap": self.unit_format(logger, requested_power_cap, "W"),
                        "message": message,
                    }
                return message
            # Set the power cap
            new_power_cap = self.convert_SI_unit(
                requested_power_cap, AMDSMIHelpers.SI_Unit.BASE, AMDSMIHelpers.SI_Unit.MICRO
            )
            amdsmi_interface.amdsmi_set_power_cap(device_handle, power_type, new_power_cap)
            if logger.is_json_format() or logger.is_csv_format():
                return {
                    "status": "success",
                    "sensor": power_type_key,
                    "power_cap": self.unit_format(logger, requested_power_cap, "W"),
                    "message": f"Successfully set {power_type_key} power cap to {requested_power_cap}W",
                }
            return f"Successfully set {power_type_key} power cap to {requested_power_cap}W"
        except amdsmi_exception.AmdSmiLibraryException as e:
            if e.get_error_code() == amdsmi_interface.amdsmi_wrapper.AMDSMI_STATUS_NO_PERM:
                raise PermissionError("Command requires elevation") from e
            error_msg = f"[{e.get_error_info(detailed=False)}] Unable to set {power_type_key} power cap to {requested_power_cap}W"
            self.error_collector.record_library_error(e.get_error_code())
            if logger.is_json_format() or logger.is_csv_format():
                return {
                    "status": "error",
                    "sensor": power_type_key,
                    "requested_power_cap": self.unit_format(logger, requested_power_cap, "W"),
                    "error": e.get_error_info(detailed=False),
                    "message": error_msg,
                }
            return error_msg

    # CLI-facing full names for the library's internal "PB"/"FB" strings
    # (amdsmi_interface.py's own string contract stays unchanged).
    NPM_BALANCING_MODE_TO_CLI = {"PB": "POWER_BALANCING", "FB": "FREQUENCY_BALANCING"}
    NPM_BALANCING_MODE_FROM_CLI = {"POWER_BALANCING": "PB", "FREQUENCY_BALANCING": "FB"}

    # Keyed by the field's lowercased, space-normalized name (see
    # _normalize_ampp_field_key). Empty "value_labels" = rename-only;
    # "display_name": None = decode-only (no rename).
    AMPP_FIELD_DISPLAY_OVERRIDES = {
        "boost_mode": {"display_name": None, "value_labels": {0: "No Boost", 1: "Boost"}},
        "node_power_balancing_mode": {
            "display_name": "node_power_management_balancing_mode",
            "value_labels": {1: "Power", 2: "Frequency"},
        },
        "node_power_boost_mode": {
            "display_name": "node_power_management_boost_mode",
            "value_labels": {0: "No Boost", 1: "Boost"},
        },
        "node_power_limit": {"display_name": "node_power_management_limit", "value_labels": {}},
        "max_ucie_dpm_level": {"display_name": None, "value_labels": {0: "lower", 1: "higher"}},
        "min_ucie_dpm_level": {"display_name": None, "value_labels": {0: "lower", 1: "higher"}},
    }

    @staticmethod
    def _normalize_ampp_field_key(name):
        """Lookup key for AMPP_FIELD_DISPLAY_OVERRIDES: lowercased and
        whitespace-normalized, more permissive than the driver's own match.
        """
        return name.strip().lower().replace(" ", "_")

    @staticmethod
    def format_ampp_field(field):
        """Return (display_name, formatted_value), decoding/renaming via
        AMPP_FIELD_DISPLAY_OVERRIDES when known, else the raw rendering.
        """
        lookup_name = AMDSMIHelpers._normalize_ampp_field_key(field["name"])
        override = AMDSMIHelpers.AMPP_FIELD_DISPLAY_OVERRIDES.get(lookup_name)
        display_name = AMDSMIHelpers.ampp_display_name(field["name"])
        current_label = None
        if override:
            current_label = override["value_labels"].get(field["value"])

        if override and current_label is not None:
            legend = ", ".join(
                f"{value}={label}" for value, label in sorted(override["value_labels"].items())
            )
            return display_name, f"{field['value']} ({legend})"

        value_str = f"{field['value']} {field['unit']}"
        if field["has_limits"]:
            value_str += f" (min={field['limit_min']}, max={field['limit_max']})"
        return display_name, value_str

    @staticmethod
    def ampp_display_name(raw_name):
        """Display-name half of format_ampp_field's rename, used to echo
        the lowercase display name in --ampp-configure's confirmation message.
        """
        lookup_name = AMDSMIHelpers._normalize_ampp_field_key(raw_name)
        override = AMDSMIHelpers.AMPP_FIELD_DISPLAY_OVERRIDES.get(lookup_name)
        return (override["display_name"] if override else None) or raw_name

    @staticmethod
    def resolve_ampp_field_key(key):
        """Inverse of format_ampp_field's rename: maps a display_name
        (case-insensitively) back to its raw key; anything else passes
        through unchanged.
        """
        lookup_name = AMDSMIHelpers._normalize_ampp_field_key(key)
        for raw_name, override in AMDSMIHelpers.AMPP_FIELD_DISPLAY_OVERRIDES.items():
            if override["display_name"] is None:
                continue  # decode-only override, not a rename, nothing to resolve
            if override["display_name"] == lookup_name:
                return raw_name
        return key

    def is_npm_enabled(self, node_handle) -> bool:
        """Check whether NPM (Node Power Management) is enabled on a node.

        No node handle counts as disabled for callers deciding between per-GPU
        and node-wide behavior. A driver read failure (AmdSmiException) or a
        malformed return missing "status" (KeyError) is NOT treated as
        "disabled": that would fail open, silently letting a per-GPU write
        through on a node where NPM might actually be enabled. Instead such
        errors propagate to the caller, matching the established precedent in
        validate_and_set_node_balancing_mode, which lets the same kind of
        error propagate rather than masking it.
        """
        if node_handle is None:
            return False
        info = amdsmi_interface.amdsmi_get_npm_info(node_handle)
        return info["status"] == amdsmi_interface.amdsmi_wrapper.AMDSMI_NPM_STATUS_ENABLED

    def validate_and_set_node_balancing_mode(self, node_handle, requested_mode, logger):
        """Validate and set the NPM balancing mode for a node.

        Args:
            node_handle: Node handle (system-wide, not per-GPU)
            requested_mode (str): "POWER_BALANCING" or "FREQUENCY_BALANCING"
            logger: AMDSMILogger instance for format-aware output

        Returns:
            dict or str: Structured data for JSON/CSV or formatted string for human-readable output
        """
        if node_handle is None:
            message = "No node handle available; cannot set balancing mode"
            self.error_collector.record(int(amdsmi_cli_exceptions.AmdSmiExitCode.DEVICE_NOT_FOUND))
            if logger.is_json_format() or logger.is_csv_format():
                return {"status": "error", "message": message}
            return message

        # Pre-check NPM enablement, mirroring validate_and_set_node_power_limit():
        # amdsmi_set_npm_balancing_mode() reports both "NPM disabled" and
        # "board/mode sysfs file missing/unreadable while NPM is enabled" as
        # the same AMDSMI_STATUS_NOT_SUPPORTED. Checking status up front lets
        # the former be reported unambiguously.
        try:
            npm_info = amdsmi_interface.amdsmi_get_npm_info(node_handle)
            if npm_info["status"] == amdsmi_interface.amdsmi_wrapper.AMDSMI_NPM_STATUS_DISABLED:
                message = "[AMDSMI_STATUS_NOT_SUPPORTED] NPM is disabled on this node; cannot set balancing mode"
                self.error_collector.record_library_error(
                    amdsmi_interface.amdsmi_wrapper.AMDSMI_STATUS_NOT_SUPPORTED
                )
                if logger.is_json_format() or logger.is_csv_format():
                    return {
                        "status": "error",
                        "requested_mode": requested_mode,
                        "error": "AMDSMI_STATUS_NOT_SUPPORTED",
                        "message": message,
                    }
                return message
        except amdsmi_exception.AmdSmiLibraryException:
            # NPM enablement couldn't be determined (e.g. npm_status sysfs file
            # unreadable); fall through and let the set call below report its
            # own error rather than masking it with a pre-check failure.
            pass

        try:
            amdsmi_interface.amdsmi_set_npm_balancing_mode(
                node_handle, self.NPM_BALANCING_MODE_FROM_CLI[requested_mode]
            )
            message = f"Successfully set NPM balancing mode to {requested_mode}"
            if logger.is_json_format() or logger.is_csv_format():
                return {"status": "success", "balancing_mode": requested_mode, "message": message}
            return message
        except amdsmi_exception.AmdSmiLibraryException as e:
            if e.get_error_code() == amdsmi_interface.amdsmi_wrapper.AMDSMI_STATUS_NO_PERM:
                raise PermissionError("Command requires elevation") from e
            if (
                e.get_error_code()
                == amdsmi_interface.amdsmi_wrapper.AMDSMI_STATUS_SETTING_UNAVAILABLE
            ):
                message = (
                    f"BALANCING_MODE: [{e.get_error_info(detailed=False)}] "
                    f"{requested_mode} is not supported on this platform"
                )
            elif e.get_error_code() == amdsmi_interface.amdsmi_wrapper.AMDSMI_STATUS_NOT_SUPPORTED:
                message = (
                    "NPM balancing mode is not supported on this node; cannot set balancing mode"
                )
            else:
                message = f"[{e.get_error_info(detailed=False)}] Unable to set NPM balancing mode to {requested_mode}"
            self.error_collector.record_library_error(e.get_error_code())
            if logger.is_json_format() or logger.is_csv_format():
                return {
                    "status": "error",
                    "requested_mode": requested_mode,
                    "error": e.get_error_info(detailed=False),
                    "message": message,
                }
            return message

    def validate_and_set_node_power_limit(self, node_handle, requested_limit, logger):
        """Validate and set the NPM (Node Power Management) power limit for a node.

        Mirrors validate_and_set_power_cap(): fetches the platform max bound via
        amdsmi_get_npm_info() (amdsmi_npm_info_t::max_node_power_limit, sourced from
        board/max_node_power_limit) and rejects out-of-range requests before ever
        issuing the write. This is an early, CLI-friendly pre-check only:
        amdsmi_set_npm_limit() itself already validates `limit` against the same
        bound internally and fails closed if that bound can't be read (see its
        docstring); this CLI-side check exists purely to fail fast and surface a
        clean, user-facing hint here rather than relying solely on the library
        call's exception.

        There is no driver-exposed minimum bound beyond positivity (no sysfs file
        or design-doc source documents a real minimum), so the lower bound enforced
        here is simply "> 0".

        Also rejects the request up front if NPM itself is disabled on this node
        (amdsmi_npm_info_t::status == AMDSMI_NPM_STATUS_DISABLED) -- there is no
        max bound to validate against in that case, and writing
        board/cur_node_power_limit while NPM is disabled has no defined effect.
        Same fail-fast pattern as the max-bound check above: amdsmi_set_npm_limit()
        itself already enforces this too, so this is a CLI-friendly early exit,
        not the sole enforcement.

        Fails closed when the platform max is unavailable ("N/A"): rather than
        allowing any positive value through in that degraded-driver scenario, the
        request is rejected outright here too, matching amdsmi_set_npm_limit()'s
        own fail-closed behavior for the same condition.

        Args:
            node_handle: Node handle obtained via amdsmi_get_node_handle()
            requested_limit: Requested node power limit value in watts
            logger: AMDSMILogger instance for format-aware output

        Returns:
            dict or str: Structured data for JSON/CSV or formatted string for human-readable output
        """
        try:
            npm_info = amdsmi_interface.amdsmi_get_npm_info(node_handle)
            max_node_power_limit = npm_info["max_node_power_limit"]

            if npm_info["status"] == amdsmi_interface.amdsmi_wrapper.AMDSMI_NPM_STATUS_DISABLED:
                raise amdsmi_cli_exceptions.AmdSmiInvalidParameterValueException(
                    sys.argv[1] if len(sys.argv) > 1 else "unknown",
                    f"{requested_limit}",
                    self.get_output_format(),
                    hint="Node power limit cannot be set: NPM is disabled on this node",
                )
            elif max_node_power_limit == "N/A":
                # Fail closed: the platform max is unreadable (degraded driver /
                # unavailable sysfs), so there is no bound to validate the
                # request against. Reject rather than let an unbounded value
                # through.
                raise amdsmi_cli_exceptions.AmdSmiInvalidParameterValueException(
                    sys.argv[1] if len(sys.argv) > 1 else "unknown",
                    f"{requested_limit}",
                    self.get_output_format(),
                    hint="Node power limit cannot be validated: platform maximum is unavailable",
                )
            elif not 0 < requested_limit <= max_node_power_limit:
                # Raise so the caller exits with a non-zero return code
                raise amdsmi_cli_exceptions.AmdSmiInvalidParameterValueException(
                    sys.argv[1] if len(sys.argv) > 1 else "unknown",
                    f"{requested_limit}",
                    self.get_output_format(),
                    hint=f"Node power limit must be between 1W and {max_node_power_limit}W",
                )

            amdsmi_interface.amdsmi_set_npm_limit(node_handle, requested_limit)
            if logger.is_json_format() or logger.is_csv_format():
                return {
                    "status": "success",
                    "requested_limit": f"{requested_limit}",
                    "message": f"Successfully set node power limit to {requested_limit} W",
                }
            return f"Successfully set node power limit to {requested_limit} W."
        except amdsmi_exception.AmdSmiLibraryException as e:
            if e.get_error_code() == amdsmi_interface.amdsmi_wrapper.AMDSMI_STATUS_NO_PERM:
                raise PermissionError("Command requires elevation") from e
            if e.get_error_code() == amdsmi_interface.amdsmi_wrapper.AMDSMI_STATUS_INVAL:
                # Raise so the caller exits with a non-zero return code, same as
                # the CLI-side bound checks above.
                raise amdsmi_cli_exceptions.AmdSmiInvalidParameterValueException(
                    sys.argv[1] if len(sys.argv) > 1 else "unknown",
                    f"{requested_limit}",
                    self.get_output_format(),
                    hint=e.get_error_info(detailed=False),
                ) from e
            error_msg = f"[{e.get_error_info(detailed=False)}] Unable to set node power limit to {requested_limit} W"
            if logger.is_json_format() or logger.is_csv_format():
                return {
                    "status": "error",
                    "requested_limit": f"{requested_limit}",
                    "error": e.get_error_info(detailed=False),
                    "message": error_msg,
                }
            return error_msg

    def prompt_reboot(self):
        """Prompt user to reboot and execute if confirmed

        Returns:
            bool: True if reboot was successful or user declined, False on error
        """
        if not sys.stdin.isatty():
            print("Reboot required for changes to take effect. Please reboot manually.")
            return True
        try:
            response = input("Would you like to reboot the system now? (y/n): ").strip().lower()
            if response in ("y", "yes"):
                return self._reboot_system()
            return True
        except (KeyboardInterrupt, EOFError):
            print()  # New line after Ctrl+C
            return True

    def _reboot_system(self):
        """Reboot the system using logind D-Bus interface

        Returns:
            bool: True if reboot initiated successfully, False otherwise
        """
        # Try systemd logind first (modern systems)
        if self._reboot_logind():
            return True

        # Fallback to systemctl/reboot command
        print("D-Bus reboot failed, falling back to systemctl...")
        import subprocess

        try:
            subprocess.run(["systemctl", "reboot"], check=True)
            return True
        except (subprocess.CalledProcessError, FileNotFoundError):
            try:
                subprocess.run(["reboot"], check=True)
                return True
            except (subprocess.CalledProcessError, FileNotFoundError):
                print("Failed to initiate reboot. Please reboot manually.")
                return False

    def _reboot_logind(self):
        """Reboot using systemd-logind D-Bus interface

        Returns:
            bool: True if reboot initiated successfully, False otherwise
        """
        # Try dbus library (most common)
        try:
            import dbus

            bus = dbus.SystemBus()
            obj = bus.get_object("org.freedesktop.login1", "/org/freedesktop/login1")
            intf = dbus.Interface(obj, "org.freedesktop.login1.Manager")
            intf.Reboot(True)  # True = interactive authentication
            return True
        except ImportError:
            pass
        except (dbus.DBusException, OSError, RuntimeError) as e:
            logging.debug(f"D-Bus reboot failed: {e}")

        return False
