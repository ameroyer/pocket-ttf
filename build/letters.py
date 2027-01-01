"""Letters-only variable cut (weight 300-700, width 75-125) for the loudness view. usage: python letters.py Fredoka.ttf OUT.woff2"""
import sys
from fontTools.ttLib import TTFont
from fontTools import subset
f=TTFont(sys.argv[1]);o=subset.Options();o.flavor='woff2';o.layout_features=['*'];o.name_IDs=['*'];s=subset.Subsetter(o);s.populate(unicodes=[*range(32,127),*range(160,384),*range(0x2010,0x2027),0x20ac]);s.subset(f)
for n in f['name'].names:
    if n.nameID in(1,3,4,6,16):n.string='PocketTTF-Letters' if n.nameID in(3,6) else 'Pocket TTF Letters'
f.flavor='woff2';f.save(sys.argv[2]);print([(a.axisTag,a.minValue,a.maxValue) for a in f['fvar'].axes])
