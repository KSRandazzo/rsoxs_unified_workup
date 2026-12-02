"""Presentation-only relabeling of captured vector figures at report build time.

Original archives, arrays, drawing layers, axes and scientific coordinates are
untouched. Recognized sample text is redrawn; unmatched historical text remains
explicitly identified as a captured title, with effective metadata above it.
"""
import io
import re
import xml.etree.ElementTree as ET

from rsoxs_unified_workup.catalog import sample_details, sample_text, sample_display_name


def present_figure(figure, original_sample, effective_sample):
    """Return a report copy with recognizable sample names/descriptors updated."""
    result = dict(figure)
    pairs = []
    old_details, new_details = sample_details(original_sample), sample_details(effective_sample)
    if old_details and new_details and old_details != new_details:
        pairs.append((old_details, new_details))
        # Earlier workups used SiNPs for every NP. This is a match against
        # historical title wording, never an inference about today's material.
        legacy = old_details.replace('NPs (', 'SiNPs (')
        if legacy != old_details:
            pairs.append((legacy, new_details))
    old_name = sample_text(original_sample.get('sample_name'))
    new_name = sample_text(effective_sample.get('sample_name')) or sample_display_name(effective_sample)
    if old_name and new_name and old_name != new_name:
        pairs.append((old_name, new_name))
    pairs = sorted(set(pairs), key=lambda pair: len(pair[0]), reverse=True)
    if not pairs:
        return dict(result, metadata_relabel_count=0)
    pattern = re.compile('|'.join(re.escape(old) for old, _ in pairs))
    replacements = dict(pairs)
    def replace(text):
        return pattern.sub(lambda match: replacements[match.group()], text)
    result['context'] = replace(result.get('context', ''))
    # Keep Matplotlib glyph definitions: other labels may refer to them.
    parser = ET.XMLParser(target=ET.TreeBuilder(insert_comments=True))
    svg = ET.fromstring(figure['svg'], parser=parser)
    namespace = 'http://www.w3.org/2000/svg'
    ET.register_namespace('', namespace)
    ET.register_namespace('xlink', 'http://www.w3.org/1999/xlink')
    ET.register_namespace('html', 'http://www.w3.org/1999/xhtml')
    from matplotlib.textpath import TextToPath
    from matplotlib.font_manager import FontProperties
    from matplotlib.path import Path
    from matplotlib.backends.backend_svg import RendererSVG
    from matplotlib.transforms import Affine2D
    renderer = RendererSVG(1, 1, io.StringIO(), metadata={'Date': None})
    text_to_path = TextToPath()
    def plain_text_path(text):
        vertices, codes = text_to_path.get_text_path(FontProperties(size=100), text, ismath=False)
        return Path(vertices, codes)
    count = 0
    parents = {child: parent for parent in svg.iter() for child in parent}
    for group in list(svg.iter('{' + namespace + '}g')):
        if not re.fullmatch(r'text_\d+', group.get('id', '')):
            continue
        parent_id = parents[group].get('id', '')
        if not re.fullmatch(r'(?:figure|axes|legend)_\d+', parent_id):
            continue  # Never relabel axis ticks, x/y labels or colorbar numbers.
        children = list(group)
        for index, comment in enumerate(children[:-1]):
            if comment.tag is not ET.Comment:
                continue
            old_text = comment.text or ''
            new_text = replace(old_text)
            if new_text == old_text:
                continue
            glyphs = children[index + 1]
            transform = glyphs.get('transform', '')
            match = re.fullmatch(r'translate\(([-\d.e]+) ([-\d.e]+)\) scale\(([-\d.e]+) ([-\d.e]+)\)', transform)
            if glyphs.tag != '{' + namespace + '}g' or not match:
                continue  # Do not guess at arbitrary transforms or mathtext.
            _, _, scale, _ = map(float, match.groups())
            if scale <= 0:
                continue
            old_path = plain_text_path(old_text)
            new_path = plain_text_path(new_text)
            old_width = old_path.get_extents().width
            new_width = new_path.get_extents().width
            if not old_width > 0 or not new_width > 0:
                continue
            # Stay within the original title's footprint; never move data panels.
            ratio = min(1., old_width / new_width)
            offset = (old_width - new_width * ratio) / 2
            path = renderer._convert_path(new_path, Affine2D().scale(ratio).translate(offset, 0), simplify=False)
            for child in list(glyphs):
                if child.tag != '{' + namespace + '}defs':
                    glyphs.remove(child)
            ET.SubElement(glyphs, '{' + namespace + '}path', {'d': path})
            ET.SubElement(glyphs, '{' + namespace + '}title').text = new_text
            comment.text = new_text.replace('--', '—').replace('<', '‹').replace('>', '›')
            count += 1
    result.update(svg=ET.tostring(svg, encoding='unicode') if count else figure['svg'], metadata_relabel_count=count)
    return result
