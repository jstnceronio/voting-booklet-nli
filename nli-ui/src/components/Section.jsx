import { ChevronDown } from 'lucide-react';
import { Badge } from './ui/badge';
import { Button } from './ui/button';
import { Card, CardContent, CardHeader } from './ui/card';
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from './ui/collapsible';

export function Section({ title, id, children, open, onOpenChange, detail }) {
  return (
    <Collapsible id={id} open={open} onOpenChange={onOpenChange} className="group/section">
      <Card className="gap-0 overflow-hidden py-0 shadow-none">
        <CardHeader className="block px-5 py-3">
          <h2>
            <CollapsibleTrigger asChild>
              <Button variant="ghost" className="w-full justify-between px-0 text-base font-semibold hover:bg-transparent">
                <span className="flex items-center gap-2">
                  {title}
                  {detail && <Badge variant="secondary" className="tabular-nums">{detail}</Badge>}
                </span>
                <ChevronDown className="size-4 text-muted-foreground transition-transform group-data-[state=open]/section:rotate-180" />
              </Button>
            </CollapsibleTrigger>
          </h2>
        </CardHeader>
        <CollapsibleContent forceMount hidden={!open}>
          <CardContent className="border-t px-5 py-5">{children}</CardContent>
        </CollapsibleContent>
      </Card>
    </Collapsible>
  );
}
