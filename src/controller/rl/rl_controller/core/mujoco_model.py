from __future__ import annotations

from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco

from .config import RobotRLConfig


def _read_model_xml(path: Path) -> ET.Element:
    """Resolve asset directories before merging MJCF roots with a shared compiler."""
    root = ET.parse(path).getroot()
    if root.tag != 'mujoco':
        raise ValueError(f'Expected a standalone MJCF model: {path}')
    mesh_dir = texture_dir = path.parent
    strip_path = False
    for compiler in root.findall('compiler'):
        asset_dir = compiler.attrib.pop('assetdir', None)
        if asset_dir is not None:
            mesh_dir = texture_dir = path.parent / asset_dir
        mesh_setting = compiler.attrib.pop('meshdir', None)
        if mesh_setting is not None:
            mesh_dir = path.parent / mesh_setting
        texture_setting = compiler.attrib.pop('texturedir', None)
        if texture_setting is not None:
            texture_dir = path.parent / texture_setting
        strip_setting = compiler.attrib.pop('strippath', None)
        if strip_setting is not None:
            strip_path = strip_setting == 'true'

    for include in root.iter('include'):
        include.set('file', str(path.parent / include.attrib['file']))

    asset_paths = (
        ('mesh', mesh_dir, ('file',)),
        ('hfield', mesh_dir, ('file',)),
        ('skin', mesh_dir, ('file',)),
        ('texture', texture_dir, ('file', 'fileright', 'fileleft', 'fileup', 'filedown', 'filefront', 'fileback')),
        ('model', path.parent, ('file',)),
    )
    for tag, directory, attributes in asset_paths:
        for element in root.iter(tag):
            for attribute in attributes:
                filename = element.get(attribute)
                if filename:
                    file = Path(filename)
                    element.set(attribute, str(directory / (file.name if strip_path else file)))
    return root


def load_mujoco_model(cfg: RobotRLConfig) -> mujoco.MjModel:
    if cfg.xml_path is not None:
        return mujoco.MjModel.from_xml_path(str(cfg.xml_path))
    if cfg.robot_xml_path is None or cfg.scene_xml_path is None:
        raise ValueError('Both robot_xml_path and scene_xml_path are required')

    robot = _read_model_xml(cfg.robot_xml_path)
    scene = _read_model_xml(cfg.scene_xml_path)
    robot.set('model', f'{cfg.robot_name} / {scene.get("model", cfg.scene_xml_path.stem)}')
    robot.extend(scene)
    return mujoco.MjModel.from_xml_string(ET.tostring(robot, encoding='unicode'))
