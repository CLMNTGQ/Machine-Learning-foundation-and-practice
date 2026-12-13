-- Run once in the SQL editor. Keep the final instructor code private.
begin;
create schema if not exists ml_arena;
revoke all on schema ml_arena from public, anon, authenticated;
create table if not exists ml_arena.owner_key (
  singleton boolean primary key default true check(singleton),
  secret uuid not null default gen_random_uuid()
);
insert into ml_arena.owner_key default values on conflict do nothing;
create table if not exists ml_arena.rooms (
  room uuid primary key default gen_random_uuid(),
  chapter int not null check(chapter between 1 and 12),
  revision bigint not null default 1,
  created_at timestamptz not null default now()
);
create table if not exists ml_arena.rounds (
  room uuid references ml_arena.rooms on delete cascade,
  chapter int, primary key(room,chapter),
  phase text not null default 'challenge',
  deadline bigint not null default 0,
  remaining bigint not null default 600000,
  duration bigint not null default 600000,
  frozen boolean not null default false
);
create table if not exists ml_arena.teams (
  room uuid references ml_arena.rooms on delete cascade,
  idx int, primary key(room,idx), credential text not null, unique(room,credential),
  alias text not null
);
create table if not exists ml_arena.votes (
  room uuid, chapter int, voter text, choice int not null,
  primary key(room,chapter,voter), foreign key(room,chapter) references ml_arena.rounds on delete cascade
);
create table if not exists ml_arena.attempts (
  room uuid, chapter int, idx int, primary key(room,chapter,idx),
  foreign key(room,chapter) references ml_arena.rounds on delete cascade,
  foreign key(room,idx) references ml_arena.teams on delete cascade,
  locked jsonb, runs jsonb not null default '[]', visible jsonb not null default '[]'
);
revoke all on all tables in schema ml_arena from public,anon,authenticated;

create or replace function ml_arena.grade(ch int,v jsonb,answers jsonb)
returns jsonb language plpgsql set search_path='' as $$
declare
  a numeric; b numeric; c numeric; d numeric; x numeric;
  i int; expected int; n int; z int;
  methods int[]:=array[0,1,2,1,2,0,0,1,1,2,1,1];
  reasons int[]:=array[1,2,0,0,1,2,1,0,0,0,2,2];
begin
  if jsonb_typeof(v) is distinct from 'array' or jsonb_array_length(v)<>(array[4,3,4,3,6,4,4,5,4,6,5,5])[ch]
     or jsonb_typeof(answers) is distinct from 'array' or jsonb_array_length(answers)<>3
     or exists(select from jsonb_array_elements(answers) t where t::text !~ '^[0-3]$')
     or (answers->>1)::int>2 or (answers->>2)::int>2 then raise exception 'Complete all checks'; end if;
  for i in 0..jsonb_array_length(v)-1 loop
    if jsonb_typeof(v->i)<>'string' or length(trim(v->>i)) not between 1 and 400 then raise exception 'Complete all fields';end if;
    if i<(array[3,2,3,2,4,4,3,4,0,4,4,4])[ch] and not(i=0 and ch in (1,6)) then
      if length(v->>i)>32 or trim(v->>i) !~ '^([0-9]+([.][0-9]*)?|[.][0-9]+)$' then raise exception 'Use non-negative decimals';end if;
      x:=(v->>i)::numeric;
      if ((ch in (1,2,5,6,8,11) or (ch=12 and i<2)) and x>1)
        or (ch in (1,4,7) and (x<>trunc(x) or x>case when ch=4 then 20 else 178 end))
        or (ch=12 and i>=2 and (x<>trunc(x) or x not between 100 and 599))
        or (ch=3 and i=0 and x<=0) then raise exception 'Check metric range'; end if;
      case i when 0 then a:=x;when 1 then b:=x;when 2 then c:=x;else d:=x;end case;
    end if;
  end loop;
  z:=(answers->>0)::int;
  if z>=(array[2,3,3,3,4,3,3,3,3,4,3,2])[ch] then raise exception 'Invalid choice'; end if;
  expected:=case ch
    when 1 then case when b<>c then b::int else -1 end
    when 2 then case when a=b then 2 when a>b then 0 else 1 end
    when 3 then case when a not in (0.01,0.1) then -1 when b=c then 2 when b<c then 0 else 1 end
    when 4 then case when a=b then 2 when a>b then 0 else 1 end
    when 5 then case when (v->>z)::numeric=greatest(a,b,c,d) then z else -1 end
    when 6 then case when d=b then 2 when d>b then 0 else 1 end
    when 7 then case when a<b or b<c then -1 when a=c then 1 else 0 end
    when 8 then case when round(a,2)<>a or round(b,2)<>b then -1 when a=b then 2 when a>b then 0 else 1 end
    when 9 then 1
    when 10 then case when a<=b and c<=d then 0 when a>b and c>d then 1 when a<=b then 2 else 3 end
    when 11 then case when abs(a-b)=abs(c-d) then 2 when abs(a-b)>abs(c-d) then 0 else 1 end
    when 12 then case when abs(a-b)<=0.000001 and c=200 and d=422 then 0 else 1 end
  end;
  return jsonb_build_array(case when z=expected then 60 else 0 end,
    case when (answers->>1)::int=methods[ch] then 20 else 0 end,
    case when (answers->>2)::int=reasons[ch] then 20 else 0 end);
end $$;

alter table ml_arena.owner_key enable row level security;
alter table ml_arena.rooms enable row level security;
alter table ml_arena.teams enable row level security;
alter table ml_arena.rounds enable row level security;
alter table ml_arena.votes enable row level security;
alter table ml_arena.attempts enable row level security;
create index if not exists attempts_by_team on ml_arena.attempts(room,idx);
-- Dedicated browser capabilities. The host code only travels in the request body.
-- Participants have random room and browser IDs, with no Supabase Auth account.
create or replace function ml_arena.handle_request(payload jsonb)
returns jsonb language plpgsql security definer set search_path=pg_catalog,ml_arena,pg_temp as $$
declare
  rid uuid:=(payload->>'room')::uuid;
  credential_hash text:=encode(sha256(convert_to(payload->>'key','UTF8')),'hex');
  host boolean:=exists(select from owner_key where secret::text=payload->>'key');
  act jsonb:=payload->'action'; op text:=act->>'op'; vals jsonb:=act->'values';
  ch int:=(payload->>'id')::int; rev bigint; me int; ts bigint;
  r rounds%rowtype; entry attempts%rowtype; label text; g jsonb; k int; pos int;
  results jsonb; reviews jsonb; freq jsonb; mine jsonb; mylock jsonb;
begin
  if length(payload::text)>20000 or jsonb_typeof(payload->'key') is distinct from 'string' or coalesce(payload->>'key','') !~ '^[0-9a-f-]{32,36}$' or ch is null or ch not between 1 and 12 then raise exception 'Invalid request';end if;
  if op='create' and not host then raise exception 'Incorrect instructor code';end if;
  if op='create' and host then
    insert into rooms(chapter) values(ch) returning room into rid;
    insert into rounds(room,chapter) select rid,generate_series(1,12);
    op:=null;
  end if;
  if host and op='latest' then
    select room into rid from rooms order by created_at desc limit 1;
    op:=null;
  end if;
  if op is not null then perform 1 from rooms where room=rid for update; end if;
  select chapter,revision into k,rev from rooms where room=rid;
  if not found then raise exception 'Class unavailable. Create a class or check your invitation.';end if;
  ts:=floor(extract(epoch from clock_timestamp())*1000);
  if op is null and rev=(payload->>'revision')::bigint then return jsonb_build_object('now',ts);end if;
  if ch<>k and op is not null and op<>'join' then raise exception 'Chapter changed. Refresh first.';end if;
  ch:=k;
  select idx into me from teams where room=rid and credential=credential_hash;
  select * into r from rounds where room=rid and chapter=ch;
  if op='join' and not host then
    label:=trim(act->>'name');
    select count(*) into k from teams where room=rid;
    if me is not null or k>=60 or coalesce(length(label),0) not between 1 and 20 or exists(select from teams where room=rid and lower(alias)=lower(label)) then raise exception 'Choose another team alias or use your existing team.';end if;
    insert into teams values(rid,k,credential_hash,label);me:=k;
  elsif op='vote' and not host then
    k:=(act->>'vote')::int;
    if r.phase<>'predict' or k is null or k<0 or k>=(array[4,3,3,3,5,3,3,3,3,4,3,4])[ch] then raise exception 'Vote unavailable';end if;
    if (select count(*) from votes where room=rid and chapter=ch)>=120 and not exists(select from votes where room=rid and chapter=ch and voter=credential_hash) then raise exception 'Poll full';end if;
    insert into votes values(rid,ch,credential_hash,k) on conflict(room,chapter,voter) do update set choice=excluded.choice;
  elsif op in ('submit','lock') and me is not null then
    if r.deadline<=ts or r.phase<>'challenge' then raise exception 'Round is closed';end if;
    insert into attempts(room,chapter,idx) values(rid,ch,me) on conflict do nothing;
    select * into entry from attempts where room=rid and chapter=ch and idx=me;
    if op='lock' then
      if ch<>6 or entry.locked is not null or jsonb_array_length(vals) is distinct from 3 then raise exception 'Invalid model lock';end if;
      perform grade(ch,vals||'["0"]'::jsonb,'[0,0,0]'::jsonb);
      update attempts set locked=vals where room=rid and chapter=ch and idx=me;
    else
      if jsonb_array_length(entry.runs)>=3 or coalesce(length(trim(act->>'reason')),0) not between 1 and 800 then raise exception 'Check your explanation and attempt limit';end if;
      if ch=6 and entry.locked is distinct from (vals-3) then raise exception 'Lock your candidate first';end if;
      g:=grade(ch,vals,act->'answers');
      entry.runs:=entry.runs||jsonb_build_object('values',vals,'reason',act->>'reason','time',ts,'grade',g,'answers',act->'answers');
      update attempts set runs=entry.runs,visible=case when r.frozen then visible else visible||jsonb_build_array(g) end where room=rid and chapter=ch and idx=me;
    end if;
  elsif op is not null and host then
    if op in ('predict','debrief','pause','select') then
      if r.deadline>0 then r.remaining:=greatest(0,r.deadline-ts);end if;
      r.deadline:=0;
      if op in ('predict','debrief') then r.phase:=op;end if;
      if op='debrief' then r.frozen:=false;end if;
    elsif op='start' and r.deadline=0 and r.remaining>0 then r.phase:='challenge';r.deadline:=ts+r.remaining;
    elsif op='extra' then
      if r.deadline>ts then r.deadline:=r.deadline+120000;
      else r.remaining:=case when r.deadline=0 then r.remaining else 0 end+120000;r.deadline:=0;end if;
      r.duration:=r.duration+120000;
    elsif op='freeze' then r.frozen:=not r.frozen;
    elsif op='close' then r.deadline:=0;r.remaining:=0;
    elsif op='reset' then r.deadline:=0;r.remaining:=600000;r.duration:=600000;
    elsif op='grade' then
      g:=act->'grade'; k:=(act->>'team')::int;pos:=(act->>'run')::int;
      if g is null or jsonb_array_length(g)<>3 or exists(select from jsonb_array_elements(g) t where t::text !~ '^[0-9]{1,2}$') or (g->>0)::int>60 or (g->>1)::int>20 or (g->>2)::int>20 then raise exception 'Invalid grade';end if;
      update attempts set runs=jsonb_set(runs,array[pos::text,'grade'],g) where room=rid and chapter=ch and idx=k and pos between 0 and jsonb_array_length(runs)-1;
      if not found then raise exception 'Unknown attempt';end if;
    else raise exception 'Unknown control or inactive timer';end if;
    if not r.frozen and op in ('grade','freeze','debrief') then
      update attempts set visible=coalesce((select jsonb_agg(x->'grade' order by ord) from jsonb_array_elements(runs) with ordinality as j(x,ord)),'[]') where room=rid and chapter=ch;
    end if;
    update rounds set deadline=r.deadline,remaining=r.remaining,duration=r.duration,frozen=r.frozen,phase=r.phase where room=rid and chapter=ch;
    if op='select' then
      ch:=(act->>'id')::int;
      select * into strict r from rounds where room=rid and chapter=ch;
    end if;
  elsif op is not null then raise exception 'Not authorized';end if;
  if op is not null then update rooms set revision=revision+1,chapter=ch where room=rid returning revision into rev;end if;
  select jsonb_agg(jsonb_build_object('name',alias,'i',idx) order by idx) into results from teams where room=rid;
  select jsonb_agg(jsonb_build_array(idx,chapter,visible,jsonb_array_length(runs))) into mine from attempts where room=rid;
  if host then select jsonb_object_agg(idx,runs) into reviews from attempts where room=rid and chapter=ch;end if;
  select locked into mylock from attempts where room=rid and chapter=ch and idx=me;
  select jsonb_agg(n order by option) into freq from
    (select option,count(choice) n from generate_series(0,(array[4,3,3,3,5,3,3,3,3,4,3,4])[ch]-1) option left join votes on room=rid and chapter=ch and choice=option group by option) counts;
  return jsonb_build_object('room',rid,'revision',rev,'host',host,'me',coalesce(me,-1),'current',ch,'id',ch,'now',ts,'end',r.deadline,'left',r.remaining,'total',r.duration,'phase',r.phase,'frozen',r.frozen,'teams',coalesce(results,'[]'),'scores',coalesce(mine,'[]'),'reviews',case when host then coalesce(reviews,'{}') end,'lock',mylock,'poll',freq,'vote',(select choice from votes where room=rid and chapter=ch and voter=credential_hash));
end $$;
revoke all on all functions in schema ml_arena from public,anon,authenticated;
grant usage on schema ml_arena to anon;
grant execute on function ml_arena.handle_request(jsonb) to anon;
create or replace function public.ml_arena_v2(payload jsonb) returns jsonb language sql security invoker set search_path='' as $$
 select ml_arena.handle_request(payload);
$$;
revoke all on function public.ml_arena_v2(jsonb) from public,authenticated;
grant execute on function public.ml_arena_v2(jsonb) to anon;
commit;
select secret as private_instructor_code from ml_arena.owner_key;
