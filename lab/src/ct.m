#import <CoreText/CoreText.h>
#import <Foundation/Foundation.h>
int main(int c,char**v){@autoreleasepool{NSArray*D=[NSJSONSerialization JSONObjectWithData:[NSData dataWithContentsOfFile:@(v[2])] options:0 error:0];
CGDataProviderRef p=CGDataProviderCreateWithFilename(v[1]);CGFontRef g=CGFontCreateWithDataProvider(p);CTFontRef f=CTFontCreateWithGraphicsFont(g,1000,0,0);
int ok=0,n=0,shown=0;double T=0;for(NSArray*d in D){NSString*s=d[0];CFAbsoluteTime t0=CFAbsoluteTimeGetCurrent();NSAttributedString*a=[[NSAttributedString alloc]initWithString:s attributes:@{(id)kCTFontAttributeName:(__bridge id)f,(id)kCTKernAttributeName:@0}];CTLineRef l=CTLineCreateWithAttributedString((__bridge CFAttributedStringRef)a);
double w[400]={0};for(id r in (__bridge NSArray*)CTLineGetGlyphRuns(l)){CTRunRef R=(__bridge CTRunRef)r;long k=CTRunGetGlyphCount(R);CGSize ad[k];CFIndex ix[k];CTRunGetAdvances(R,CFRangeMake(0,0),ad);CTRunGetStringIndices(R,CFRangeMake(0,0),ix);for(long i=0;i<k;i++)w[ix[i]]+=ad[i].width;}T+=CFAbsoluteTimeGetCurrent()-t0;
for(int i=0;i<(int)s.length;i++){int e=[d[1][i] intValue];if(e<-999)continue;UniChar ch=[s characterAtIndex:i];CGGlyph q;CTFontGetGlyphsForCharacters(f,&ch,&q,1);CGSize z;CTFontGetAdvancesForGlyphs(f,0,&q,&z,1);int got=(int)lround(w[i]-z.width);n++;if(got==e)ok++;else if(shown++<6)printf("%s @%d want %d got %d\n",[[s substringToIndex:MIN(24,s.length)] UTF8String],i,e,got);}}
printf("CoreText: %d of %d letters match, %.2f ms per sentence\n",ok,n,T*1000/D.count);}}
