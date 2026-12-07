"""Remove explicitly selected initial samples from offline replay deliveries."""

from apl_autotraining.contracts.tri_contract import light_name
from apl_autotraining.nonchiprc.receiving.apl_io import time_value


def exclude_training_images(root, exclusions, config):
    prefix = (
        root.attrib['cModel'],
        root.attrib['StationId'],
        time_value(root.attrib['fdate']).strftime('%Y%m%d%H%M%S'),
    )
    removed = 0
    for board in root.findall('./Board'):
        for component in list(board.findall('./Component')):
            excluded_paths = set()
            for images in component.findall('./CompImage'):
                for node in list(images.findall('./Image')):
                    key = (
                        *prefix,
                        component.attrib['CompName'],
                        light_name(node, config),
                    )
                    if key in exclusions:
                        excluded_paths.add(node.attrib['PicPath'])
                        images.remove(node)
                        removed += 1
            if excluded_paths:
                retained_paths = {
                    node.get('PicPath')
                    for node in component.findall('./CompImage/Image')
                }
                for window in list(component.findall('./Window')):
                    if window.get('PicPath') in excluded_paths - retained_paths:
                        component.remove(window)
                if not component.findall('./CompImage/Image'):
                    board.remove(component)
    return removed
