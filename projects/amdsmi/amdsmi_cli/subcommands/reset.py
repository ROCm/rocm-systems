#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

import logging
import sys

from amdsmi_cli_exceptions import AmdSmiRequiredCommandException
from amdsmi_cli_exceptions import AmdSmiInvalidParameterException
from amdsmi_cli_exceptions import AmdSmiExitCode
from amdsmi_helpers import AMDSMIHelpers

from amdsmi import amdsmi_exception, amdsmi_interface


class ResetCommands:
    def reset(
        self,
        args,
        multiple_devices=False,
        gpu=None,
        gpureset=None,
        clocks=None,
        fans=None,
        profile=None,
        xgmierr=None,
        perf_determinism=None,
        power_cap=None,
        clean_local_data=None,
        mem_carveout=None,
        gtt=None,
    ):
        """Issue reset commands to target gpu(s)

        Args:
            args (Namespace): Namespace containing the parsed CLI args
            multiple_devices (bool, optional): True if checking for multiple devices. Defaults to False.
            gpu (device_handle, optional): device_handle for target device. Defaults to None.
            gpureset (bool, optional): Value override for args.gpureset. Defaults to None.
            clocks (bool, optional): Value override for args.clocks. Defaults to None.
            fans (bool, optional): Value override for args.fans. Defaults to None.
            profile (bool, optional): Value override for args.profile. Defaults to None.
            xgmierr (bool, optional): Value override for args.xgmierr. Defaults to None.
            perf_determinism (bool, optional): Value override for args.perf_determinism. Defaults to None.
            power_cap (bool, optional): Value override for args.power_cap. Defaults to None.
            clean_local_data (bool, optional): Value override for args.run_cleaner_shader. Defaults to None.

        Raises:
            AmdSmiInvalidParameterException: If an invalid parameter combination is provided (e.g. --gtt with --gpu)
            AmdSmiRequiredCommandException: If no reset subcommand argument is provided
            PermissionError: If a reset operation requires elevation (AMDSMI_STATUS_NO_PERM)

        Return:
            Nothing
        """
        # Hive checks made by this command's up-front confirmation, keyed by GPU ID.
        if not multiple_devices:
            self._hive_checks = {}

        # Set args.* to passed in arguments
        if gpu:
            args.gpu = gpu
        if gpureset:
            args.gpureset = gpureset
        if clocks:
            args.clocks = clocks
        if fans:
            args.fans = fans
        if profile:
            args.profile = profile
        if xgmierr:
            args.xgmierr = xgmierr
        if perf_determinism:
            args.perf_determinism = perf_determinism
        if power_cap:
            args.power_cap = power_cap
        if clean_local_data:
            args.clean_local_data = clean_local_data
        # Normalize gpureset: not available on VMs
        if not self.helpers.is_baremetal():
            args.gpureset = False

        # Special GTT handling (system-wide, not per-GPU) — handle before device dispatch
        if hasattr(args, "gtt") and args.gtt:
            if hasattr(args, "gpu") and args.gpu is not None:
                msg = (
                    "amd-smi reset: error: argument --gtt: not allowed with argument --gpu/-g "
                    "(--gtt is a system-wide setting, not per-GPU)"
                )
                raise AmdSmiInvalidParameterException(
                    "reset", "--gtt", self.helpers.get_output_format(), msg
                )
            try:
                amdsmi_interface.amdsmi_reset_ttm_pages_limit()
                self.logger.output["reset_gtt"] = (
                    "Successfully reset GTT to system default. "
                    "Takes effect after the next reboot — "
                    "current values shown by 'amd-smi node --gtt' still reflect the previous boot."
                )
                self.logger.print_output()
                self.helpers.prompt_reboot()
                return
            except amdsmi_exception.AmdSmiLibraryException as e:
                if e.get_error_code() == amdsmi_interface.amdsmi_wrapper.AMDSMI_STATUS_NO_PERM:
                    raise PermissionError("Command requires elevation") from e
                self.logger.output["reset_gtt"] = (
                    f"[{e.get_error_info(detailed=False)}] Unable to reset GTT"
                )
                self.helpers.error_collector.record_library_error(e.get_error_code())
                self.logger.print_output()
                return

        # Handle No GPU passed
        if args.gpu == None:
            args.gpu = self.device_handles

        if not self.group_check_printed:
            self.helpers.check_required_groups()
            self.group_check_printed = True

        # Mode-1 gpureset is hive-wide on XGMI.
        # Group GPUs by hive and reset each hive only once.
        gpus_to_reset = []

        if args.gpureset and isinstance(args.gpu, list) and len(args.gpu) > 1:
            # Group GPUs by their XGMI hive ID.
            # If GPU not in a hive or no hive info, reset individually.
            hive_to_gpus = {}
            gpus_without_hive = []

            for gpu in args.gpu:
                # UALink GPUs share a KFD hive ID, but reset is per device.
                if self.helpers.device_has_ualink(gpu):
                    gpus_without_hive.append(gpu)
                    continue
                try:
                    xgmi_info = amdsmi_interface.amdsmi_get_xgmi_info(gpu)
                    if isinstance(xgmi_info, dict):
                        hive_id = xgmi_info.get("xgmi_hive_id", None)
                        if hive_id is not None and hive_id != 0:
                            if hive_id not in hive_to_gpus:
                                hive_to_gpus[hive_id] = []
                            hive_to_gpus[hive_id].append(gpu)
                        else:
                            gpus_without_hive.append(gpu)
                    else:
                        gpus_without_hive.append(gpu)
                except:
                    gpus_without_hive.append(gpu)

            # For each hive, reset using the first GPU (resets entire hive)
            for hive_id, gpu_list in hive_to_gpus.items():
                gpus_to_reset.append(gpu_list[0])

            # Add all non-hive GPUs to reset individually
            gpus_to_reset.extend(gpus_without_hive)

            # One confirmation covering every GPU whose reset also resets other GPUs. Keep each
            # result so the reset step reports the same GPUs the user agreed to.
            hive_warnings = []
            already_named = set()
            for gpu in [gpu_list[0] for gpu_list in hive_to_gpus.values()] + gpus_without_hive:
                peer_ids, unread_ids = self._xgmi_hive_peer_ids(gpu)
                gpu_id = self.helpers.get_gpu_id_from_device_handle(gpu)
                self._hive_checks[gpu_id] = (peer_ids, unread_ids)
                # Skip a GPU already named as "could not read" in another GPU's warning.
                if peer_ids is None and gpu_id in already_named:
                    continue
                already_named.update(unread_ids)
                warning = self._hive_reset_warning(gpu, peer_ids, unread_ids)
                if warning:
                    hive_warnings.append(warning)
            if hive_warnings:
                self.helpers.confirm_gpu_reset_warning("\n".join(hive_warnings))

            # Update args.gpu to only the GPUs to reset
            if gpus_to_reset:
                args.gpu = gpus_to_reset

        # Handle multiple GPUs
        handled_multiple_gpus, device_handle = self.helpers.handle_gpus(
            args, self.logger, self.reset
        )
        if handled_multiple_gpus:
            return  # This function is recursive

        args.gpu = device_handle

        # Get gpu_id for logging
        gpu_id = self.helpers.get_gpu_id_from_device_handle(args.gpu)

        # Error if no subcommand args are passed
        if self.helpers.is_baremetal():
            if not any(
                [
                    args.gpureset,
                    args.clocks,
                    args.fans,
                    args.profile,
                    args.xgmierr,
                    args.perf_determinism,
                    args.power_cap,
                    args.clean_local_data,
                ]
            ):
                command = " ".join(sys.argv[1:])
                raise AmdSmiRequiredCommandException(command, self.logger.format)
        else:
            if not any([args.clean_local_data]):
                command = " ".join(sys.argv[1:])
                raise AmdSmiRequiredCommandException(command, self.logger.format)

        #######################
        # BM commands - START #
        #######################

        if self.helpers.is_baremetal():
            if args.gpureset:
                if self.helpers.is_amd_device(args.gpu):
                    # amdgpu mode-1 resets the whole XGMI hive. Find the other hive GPUs
                    # before the reset; the GPUs are busy right after it. When all GPUs were
                    # checked and confirmed up front, reuse that result and don't ask again.
                    checked = self._hive_checks.pop(gpu_id, None) if multiple_devices else None
                    peer_list, unread_ids = checked or self._xgmi_hive_peer_ids(args.gpu)
                    warning = self._hive_reset_warning(args.gpu, peer_list, unread_ids)
                    if warning and checked is None:
                        self.helpers.confirm_gpu_reset_warning(warning)
                    hive_note = (
                        f" and {self._gpu_ids_text(peer_list)} in its XGMI hive"
                        if peer_list
                        else ""
                    )
                    try:
                        amdsmi_interface.amdsmi_reset_gpu(args.gpu)
                        result = "Successfully reset GPU" + hive_note
                    except amdsmi_exception.AmdSmiLibraryException as e:
                        if (
                            e.get_error_code()
                            == amdsmi_interface.amdsmi_wrapper.AMDSMI_STATUS_NO_PERM
                        ):
                            raise PermissionError("Command requires elevation") from e
                        result = f"[{e.get_error_info(detailed=False)}] Unable to reset GPU"
                        self.logger.store_output(args.gpu, "gpu_reset", result)
                        self.helpers.error_collector.record_library_error(e.get_error_code())
                        if multiple_devices:
                            self.logger.store_multiple_device_output()
                            return
                        self.logger.print_output()
                        self.logger.clear_multiple_devices_output()
                        return
                else:
                    result = "Unable to reset non-amd GPU"
                    self.helpers.error_collector.record(AmdSmiExitCode.DEVICE_NOT_FOUND)
                self.logger.store_output(args.gpu, "gpu_reset", result)
                if multiple_devices:
                    self.logger.store_multiple_device_output()
                    return
                self.logger.print_output()
                self.logger.clear_multiple_devices_output()
                return
            if args.clocks:
                reset_clocks_results = {"overdrive": "", "clocks": "", "performance": ""}
                try:
                    amdsmi_interface.amdsmi_set_gpu_overdrive_level(args.gpu, 0)
                    reset_clocks_results["overdrive"] = "Overdrive set to 0"
                except amdsmi_exception.AmdSmiLibraryException as e:
                    if e.get_error_code() == amdsmi_interface.amdsmi_wrapper.AMDSMI_STATUS_NO_PERM:
                        raise PermissionError("Command requires elevation") from e
                    logging.debug(
                        "Failed to reset overdrive on gpu %s | %s", gpu_id, e.get_error_info()
                    )
                    reset_clocks_results["overdrive"] = (
                        f"[{e.get_error_info(detailed=False)}] Unable to reset overdrive to 0"
                    )
                    self.helpers.error_collector.record_library_error(e.get_error_code())
                    # continue to reset clocks and performance level
                try:
                    level_auto = amdsmi_interface.AmdSmiDevPerfLevel.AUTO
                    amdsmi_interface.amdsmi_set_gpu_perf_level(args.gpu, level_auto)
                    reset_clocks_results["clocks"] = "Successfully reset performance level to auto"
                except amdsmi_exception.AmdSmiLibraryException as e:
                    if e.get_error_code() == amdsmi_interface.amdsmi_wrapper.AMDSMI_STATUS_NO_PERM:
                        raise PermissionError("Command requires elevation") from e
                    reset_clocks_results["clocks"] = (
                        f"[{e.get_error_info(detailed=False)}] Unable to reset performance level to auto"
                    )
                    self.helpers.error_collector.record_library_error(e.get_error_code())
                    logging.debug(
                        "Failed to reset perf level on gpu %s | %s", gpu_id, e.get_error_info()
                    )

                try:
                    # TODO: Check why this is called twice?
                    level_auto = amdsmi_interface.AmdSmiDevPerfLevel.AUTO
                    amdsmi_interface.amdsmi_set_gpu_perf_level(args.gpu, level_auto)
                    reset_clocks_results["performance"] = (
                        "Successfully reset performance level to auto"
                    )
                except amdsmi_exception.AmdSmiLibraryException as e:
                    if e.get_error_code() == amdsmi_interface.amdsmi_wrapper.AMDSMI_STATUS_NO_PERM:
                        raise PermissionError("Command requires elevation") from e
                    reset_clocks_results["performance"] = (
                        f"[{e.get_error_info(detailed=False)}] Unable to reset performance level to auto"
                    )
                    self.helpers.error_collector.record_library_error(e.get_error_code())
                    logging.debug(
                        "Failed to reset perf level on gpu %s | %s", gpu_id, e.get_error_info()
                    )

                self.logger.store_output(args.gpu, "reset_clocks", reset_clocks_results)
                if multiple_devices:
                    self.logger.store_multiple_device_output()
                    return
                self.logger.print_output()
                self.logger.clear_multiple_devices_output()
                return
            if args.fans:
                try:
                    amdsmi_interface.amdsmi_reset_gpu_fan(args.gpu, 0)
                    result = "Successfully reset fan speed to driver control"
                except amdsmi_exception.AmdSmiLibraryException as e:
                    if e.get_error_code() == amdsmi_interface.amdsmi_wrapper.AMDSMI_STATUS_NO_PERM:
                        raise PermissionError("Command requires elevation") from e
                    result = f"[{e.get_error_info(detailed=False)}] Unable to reset fan speed to driver control"
                    logging.debug("Failed to reset fans on gpu %s | %s", gpu_id, e.get_error_info())
                    self.helpers.store_device_error(
                        self.logger, args.gpu, "reset_fans", result, exception=e
                    )
                    if multiple_devices:
                        self.logger.store_multiple_device_output()
                        return
                    self.logger.print_output()
                    self.logger.clear_multiple_devices_output()
                    return
                self.logger.store_output(args.gpu, "reset_fans", result)
                if multiple_devices:
                    self.logger.store_multiple_device_output()
                    return
                self.logger.print_output()
                self.logger.clear_multiple_devices_output()
                return
            if args.profile:
                reset_profile_results = {"power_profile": "N/A"}
                try:
                    power_profile_mask = (
                        amdsmi_interface.AmdSmiPowerProfilePresetMasks.BOOTUP_DEFAULT
                    )
                    amdsmi_interface.amdsmi_set_gpu_power_profile(args.gpu, 0, power_profile_mask)
                    reset_profile_results["power_profile"] = (
                        "Successfully reset Power Profile to default (bootup default)"
                    )
                except amdsmi_exception.AmdSmiLibraryException as e:
                    if e.get_error_code() == amdsmi_interface.amdsmi_wrapper.AMDSMI_STATUS_NO_PERM:
                        raise PermissionError("Command requires elevation") from e
                    reset_profile_results["power_profile"] = (
                        f"[{e.get_error_info(detailed=False)}] Unable to reset Power Profile to default (bootup default)"
                    )
                    self.helpers.error_collector.record_library_error(e.get_error_code())
                    logging.debug(
                        "Failed to reset power profile on gpu %s | %s", gpu_id, e.get_error_info()
                    )

                self.logger.store_output(args.gpu, "reset_profile", reset_profile_results)
                if multiple_devices:
                    self.logger.store_multiple_device_output()
                    return
                self.logger.print_output()
                self.logger.clear_multiple_devices_output()
                return
            if args.xgmierr:
                try:
                    amdsmi_interface.amdsmi_reset_gpu_xgmi_error(args.gpu)
                    result = "Successfully reset XGMI Error count"
                except amdsmi_exception.AmdSmiLibraryException as e:
                    if e.get_error_code() == amdsmi_interface.amdsmi_wrapper.AMDSMI_STATUS_NO_PERM:
                        raise PermissionError("Command requires elevation") from e
                    logging.debug(
                        "Failed to reset xgmi error count on gpu %s | %s",
                        gpu_id,
                        e.get_error_info(),
                    )
                    result = (
                        f"[{e.get_error_info(detailed=False)}] Unable to reset XGMI Error count"
                    )
                    self.helpers.store_device_error(
                        self.logger, args.gpu, "reset_xgmi_err", result, exception=e
                    )
                    if multiple_devices:
                        self.logger.store_multiple_device_output()
                        return
                    self.logger.print_output()
                    self.logger.clear_multiple_devices_output()
                    return
                self.logger.store_output(args.gpu, "reset_xgmi_err", result)
                if multiple_devices:
                    self.logger.store_multiple_device_output()
                    return
                self.logger.print_output()
                self.logger.clear_multiple_devices_output()
                return
            if args.perf_determinism:
                try:
                    level_auto = amdsmi_interface.AmdSmiDevPerfLevel.AUTO
                    amdsmi_interface.amdsmi_set_gpu_perf_level(args.gpu, level_auto)
                    result = "Successfully reset Performance Level to default (auto)"
                except amdsmi_exception.AmdSmiLibraryException as e:
                    if e.get_error_code() == amdsmi_interface.amdsmi_wrapper.AMDSMI_STATUS_NO_PERM:
                        raise PermissionError("Command requires elevation") from e
                    logging.debug(
                        "Failed to set perf level on gpu %s | %s", gpu_id, e.get_error_info()
                    )
                    result = f"[{e.get_error_info(detailed=False)}] Unable to reset Performance Level to default (auto)"
                    self.helpers.store_device_error(
                        self.logger, args.gpu, "reset_perf_determinism", result, exception=e
                    )
                    if multiple_devices:
                        self.logger.store_multiple_device_output()
                        return
                    self.logger.print_output()
                    self.logger.clear_multiple_devices_output()
                    return
                self.logger.store_output(args.gpu, "reset_perf_determinism", result)
                if multiple_devices:
                    self.logger.store_multiple_device_output()
                    return
                self.logger.print_output()
                self.logger.clear_multiple_devices_output()
                return
            if args.power_cap:
                final_output = {"ppt0": "N/A", "ppt1": "N/A"}
                power_limit_types = {}
                for power_type in amdsmi_interface.AmdSmiPowerCapType:
                    # Strip 'AMDSMI_POWER_CAP_TYPE_' prefix and convert to lowercase
                    key = power_type.name.replace("AMDSMI_POWER_CAP_TYPE_", "").lower()
                    power_limit_types[key] = "N/A"
                current_sensor_num = 0

                try:
                    power_cap_types = amdsmi_interface.amdsmi_get_supported_power_cap(args.gpu)
                    for sensor in power_cap_types["sensor_inds"]:
                        current_sensor_num = sensor
                        power_cap_info = amdsmi_interface.amdsmi_get_power_cap_info(
                            args.gpu, sensor
                        )
                        logging.debug(
                            f"Power cap info for gpu {gpu_id} ppt{sensor} | {power_cap_info}"
                        )
                        default_power_cap_in_mw = power_cap_info["default_power_cap"]
                        default_power_cap_in_w = self.helpers.convert_SI_unit(
                            default_power_cap_in_mw, AMDSMIHelpers.SI_Unit.MICRO
                        )
                        current_power_cap_in_mw = power_cap_info["power_cap"]
                        current_power_cap_in_w = self.helpers.convert_SI_unit(
                            current_power_cap_in_mw, AMDSMIHelpers.SI_Unit.MICRO
                        )
                        sensor_name = power_cap_types["sensor_types"][sensor]
                        # Strip 'AMDSMI_POWER_CAP_TYPE_' prefix and convert to lowercase
                        sensor_key = sensor_name.name.replace("AMDSMI_POWER_CAP_TYPE_", "").lower()
                        power_limit_types[sensor_key] = (
                            default_power_cap_in_w,
                            current_power_cap_in_w,
                        )
                        amdsmi_interface.amdsmi_set_power_cap(
                            args.gpu, sensor, default_power_cap_in_mw
                        )
                        final_output[f"ppt{current_sensor_num}"] = (
                            f"Successfully reset power cap to {default_power_cap_in_w}W"
                        )
                except amdsmi_exception.AmdSmiLibraryException as e:
                    if e.get_error_code() == amdsmi_interface.amdsmi_wrapper.AMDSMI_STATUS_NO_PERM:
                        raise PermissionError("Command requires elevation") from e
                    final_output[f"ppt{current_sensor_num}"] = (
                        f"[{e.get_error_info(detailed=False)}] Unable to reset cap to default power cap"
                    )
                    self.helpers.error_collector.record_library_error(e.get_error_code())
                self.logger.store_output(args.gpu, "powercap", final_output)
                if multiple_devices:
                    self.logger.store_multiple_device_output()
                    return
                self.logger.print_output()
                self.logger.clear_multiple_devices_output()

        #######################
        # BM commands - END   #
        #######################

        if args.clean_local_data:
            try:
                amdsmi_interface.amdsmi_clean_gpu_local_data(args.gpu)
                result = "Successfully clean GPU local data"
            except amdsmi_exception.AmdSmiLibraryException as e:
                if e.get_error_code() == amdsmi_interface.amdsmi_wrapper.AMDSMI_STATUS_NO_PERM:
                    raise PermissionError("Command requires elevation") from e
                result = f"[{e.get_error_info(detailed=False)}] Unable to clean local data"
                self.helpers.store_device_error(
                    self.logger, args.gpu, "clean_local_data", result, exception=e
                )
                if multiple_devices:
                    self.logger.store_multiple_device_output()
                    return
                self.logger.print_output()
                self.logger.clear_multiple_devices_output()
                return
            self.logger.store_output(args.gpu, "clean_local_data", result)
            if multiple_devices:
                self.logger.store_multiple_device_output()
                return
            self.logger.print_output()
            self.logger.clear_multiple_devices_output()
            return

    def _xgmi_hive_peer_ids(self, device_handle):
        """Return (peer_ids, unread_ids) for device_handle's XGMI hive.

        peer_ids are the other GPUs reset with it, or None when its own hive cannot be read.
        unread_ids are GPUs whose hive could not be read, so they may also be reset.
        UALink GPUs share a hive ID but reset per device, so they have no peers.
        """
        if self.helpers.device_has_ualink(device_handle):
            return [], []
        try:
            hive_id = amdsmi_interface.amdsmi_get_xgmi_info(device_handle)["xgmi_hive_id"]
        except amdsmi_exception.AmdSmiLibraryException:
            # A GPU outside a hive reports hive ID 0, so an error means membership is unknown.
            return None, []
        except (amdsmi_exception.AmdSmiException, KeyError, TypeError):
            return [], []
        if not hive_id:
            return [], []
        gpu_id = self.helpers.get_gpu_id_from_device_handle(device_handle)
        peer_ids = []
        unread_ids = []
        for handle in self.device_handles:
            # A UALink GPU can report the same hive ID but resets on its own.
            if self.helpers.device_has_ualink(handle):
                continue
            peer_id = self.helpers.get_gpu_id_from_device_handle(handle)
            if peer_id == gpu_id:
                continue
            try:
                peer_hive_id = amdsmi_interface.amdsmi_get_xgmi_info(handle)["xgmi_hive_id"]
            except amdsmi_exception.AmdSmiLibraryException:
                unread_ids.append(peer_id)
                continue
            except (amdsmi_exception.AmdSmiException, KeyError, TypeError):
                continue
            if peer_hive_id == hive_id:
                peer_ids.append(peer_id)
        return peer_ids, unread_ids

    def _hive_reset_warning(self, device_handle, peer_ids, unread_ids=()):
        """Return the pre-reset warning for device_handle, or "" when no other GPU is affected."""
        gpu_id = self.helpers.get_gpu_id_from_device_handle(device_handle)
        if peer_ids is None:
            return (
                f"Could not read XGMI hive information for GPU {gpu_id}. If it is in an XGMI"
                " hive, every GPU in the hive will also be reset."
            )
        if not peer_ids and not unread_ids:
            return ""
        warnings = []
        if peer_ids:
            warnings.append(
                f"Resetting GPU {gpu_id} also resets {self._gpu_ids_text(peer_ids)}"
                " in the same XGMI hive."
            )
        if unread_ids:
            warnings.append(
                f"Could not read XGMI hive information for {self._gpu_ids_text(unread_ids)},"
                f" which may also be reset with GPU {gpu_id}."
            )
        return " ".join(warnings)

    @staticmethod
    def _gpu_ids_text(gpu_ids):
        """Return "GPU 1" or "GPUs 1, 2" for a list of GPU IDs."""
        return f"GPU{'s' if len(gpu_ids) > 1 else ''} {', '.join(map(str, gpu_ids))}"
